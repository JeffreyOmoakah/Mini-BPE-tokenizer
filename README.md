# mini-bpe

**A byte-level BPE tokenizer in ~490 lines of dependency-free Python — trained from scratch, then benchmarked against `tiktoken`.**

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![Runtime dependencies](https://img.shields.io/badge/runtime%20dependencies-none-brightgreen)](#design-decisions)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

`mini-bpe` learns a byte-pair-encoding vocabulary from a text file, encodes text to token ids, and decodes ids back to text losslessly. `scripts/compare_tiktoken.py` then puts it next to OpenAI's real tokenizers on the same held-out text so the numbers are honest instead of aspirational.

If you have ever wondered what exactly a tokenizer does, this repo is small enough to read in one sitting and complete enough to trust.

---

## Quickstart

```bash
git clone https://github.com/JeffreyOmoakah/Mini-BPE-tokenizer
cd Mini-BPE-tokenizer

# 1. Train a tokenizer on the bundled corpus (~2 s)
python3 -m minibpe train -i data/corpus.txt -o models/mini-bpe-1024.json -v 1024 --min-frequency 1

# 2. Encode and decode
python3 -m minibpe encode -m models/mini-bpe-1024.json "Hello, café world! 🎉"
python3 -m minibpe decode -m models/mini-bpe-1024.json 72 809 108 111 44 972 102 195 169 276 277 108 100 33 32 240 159 142 137

# 3. Compare with tiktoken
pip install tiktoken
python3 scripts/compare_tiktoken.py --model models/mini-bpe-1024.json
```

A trained 1024-token model is committed at [`models/mini-bpe-1024.json`](models/mini-bpe-1024.json), so steps 2 and 3 work on a fresh clone with no training run. No installation step is required — the `minibpe` package sits at the repo root, so `python3 -m minibpe` runs in place.

Install it as a proper package (adds a `mini-bpe` console script) if you want to use it from elsewhere:

```bash
pip install -e .                 # tokenizer only, zero dependencies
pip install -e ".[compare]"      # + tiktoken for the benchmark harness
```

Python 3.9+ is required. There are no runtime dependencies; `tiktoken` is only needed by the comparison script.

---

## Python API

```python
from minibpe import train, Tokenizer

corpus = open("data/corpus.txt", encoding="utf-8").read()
tok = train(corpus, vocab_size=1024, min_frequency=1, special_tokens=["<|endoftext|>"])

ids = tok.encode("the tokenizer learns merges")
# [490, 334, 582, 399]

tok.decode(ids)             # 'the tokenizer learns merges'
len(tok)                    # 1024  -> 256 bytes + 767 merges + 1 special
tok.token_labels(ids)       # ["b'the'", "b' tokenizer'", "b' learns'", "b' merges'"]

tok.save("models/my-model.json")
same = Tokenizer.load("models/my-model.json")
assert same.encode("anything") == tok.encode("anything")
```

### API surface

| Member | What it does |
| --- | --- |
| `train(corpus, vocab_size=1024, *, min_frequency=2, special_tokens=(), pattern=DEFAULT_PATTERN, verbose=False)` | Learns merges from a `str` corpus and returns a `Tokenizer`. `vocab_size` is a **target**, not a guarantee (see [limits](#where-it-breaks)). |
| `Tokenizer(merges, pattern=..., special_tokens=...)` | Builds a tokenizer from an ordered merge list. |
| `.encode(text, allowed_special="none")` | `str -> list[int]`. Pass `"all"` or an explicit collection to emit special tokens. |
| `.encode_ordinary(text)` | Same as the default; special tokens are treated as plain text. |
| `.decode(ids, errors="replace")` | `list[int] -> str`; reassembles UTF-8 across token boundaries first. |
| `.decode_bytes(ids)` | `list[int] -> bytes`, lossless, no UTF-8 guessing. |
| `.token_bytes(ids)` / `.token_labels(ids)` | Inspect what is inside each id. |
| `.vocab_size`, `.merges`, `.ranks`, `.special_tokens`, `.pattern` | Model internals, in rank order. |
| `.save(path)` / `Tokenizer.load(path)` / `.to_dict()` / `.from_dict(d)` | JSON persistence. |
| `pre_tokenize(text, pattern=DEFAULT_PATTERN)` | The regex split used before merging. |

Errors are deliberate: encoding a non-`str` raises `TypeError`, an unknown id raises `KeyError`, an unknown special token raises `ValueError`, a corrupt model file raises `ValueError`, and a missing model raises `FileNotFoundError` with the command to create one.

---

## How it works

Four steps, no magic numbers.

**1. Start from bytes.** The base vocabulary is exactly the 256 byte values. Every piece of text becomes a list of single-byte symbols. This is why any UTF-8 string — emoji, Chinese, Thai, stray control characters — encodes without an `<unk>` token. The reasoning is laid out in [UTF-8 Everywhere](https://utf8everywhere.org/).

**2. Pre-tokenize.** Before learning anything, text is split by a small regex into pieces: runs of ASCII letters, runs of digits, runs of punctuation, runs of whitespace. Merges are only counted *inside* a piece, so a merge can never span a word boundary. This one step is why a merge learned on `"the"` does not glue onto the next word. The regex is GPT-2's, from [Radford et al., 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).

```python
>>> pre_tokenize("hello world, 42!")
['hello', ' world', ',', ' 42', '!']
```

**3. Learn merges.** Count every adjacent symbol pair in the pre-tokenized corpus (weighted by piece frequency), merge the most frequent pair into a new symbol, record it, repeat. This is [Gage's BPE algorithm from 1994](https://en.wikipedia.org/wiki/Byte_pair_encoding), repurposed as a tokenizer by [Sennrich et al., 2016](https://arxiv.org/abs/1508.07909). Rank matters: the merge's index is its priority when encoding. Ties break on byte order, so the same corpus and vocabulary size always produce the same model, byte for byte.

The first merges learned by the committed model, in order, are:

```
b' ' + b't'  -> b' t'
b' ' + b'a'  -> b' a'
b'h' + b'e'  -> b'he'
b'i' + b'n'  -> b'in'
b'e' + b'r'  -> b'er'
b' t' + b'he' -> b' the'      # built from two earlier merges
```

**4. Encode / decode.** Encoding applies the lowest-ranked applicable merge repeatedly inside each piece, with a cache for repeated pieces (`" the"` is the same bytes every time). Decoding looks ids up in a table, concatenates the bytes, and only then decodes UTF-8 — so a character split across two tokens still comes back exactly.

---

## Results vs. tiktoken

Measured with `scripts/compare_tiktoken.py` on [`data/sample.txt`](data/sample.txt) — 428 characters / 433 bytes that the mini model **never trained on**, and that contains code, currency, accented text and thousands-separators.

| Tokenizer | Vocabulary | Tokens | Bytes per token | Chars per 100 tokens |
| --- | ---: | ---: | ---: | ---: |
| **mini-bpe (this repo, `models/mini-bpe-1024.json`)** | **1,024** | **218** | **1.99** | **196** |
| tiktoken `gpt2` | 50,257 | 137 | 3.16 | 312 |
| tiktoken `cl100k_base` | 100,277 | 122 | 3.55 | 351 |
| tiktoken `o200k_base` | 200,019 | 119 | 3.64 | 360 |

Every tokenizer in that table round-trips the sample exactly (`decode(encode(x)) == x` is checked, not assumed).

The honest reading: a model trained on one 7.7 KB file spends **about 60% more tokens than `gpt2` (a vocabulary 49× larger) and 80% more than `cl100k_base` (98× larger)**. That is the expected outcome, and the point of measuring it. The interesting part is *where* the gap comes from — the small model handles the common vocabulary fine and falls back to bytes for anything rare:

```
text:       "The tokenizer compresses text, and everything downstream inherits its mistakes."

mini-bpe:   The | tokenizer | compress | es | text | , | and | every | thing | d | ow | n | st | re | a | m | ...
cl100k:     The | tokenizer | compress | es | text | , | and | everything | downstream | inherits | its | mistakes | .
```

`everything` is split into `every`+`thing` because both halves were frequent enough; `downstream` degrades to bytes because it never appeared in a 7.7 KB corpus.

### Vocabulary size vs. compression

Same sample, same trainer, only the vocabulary budget changes:

| Vocabulary | Tokens on sample | Bytes/token | Train time |
| ---: | ---: | ---: | ---: |
| 256 (bytes only) | 433 | 1.00 | 0.0 s |
| 512 | 259 | 1.67 | ≈0.7 s |
| 1,024 | 218 | 1.99 | ≈2 s |
| 1,564 (ceiling for this corpus) | 207 | 2.09 | ≈2.5 s |

Two things worth noticing. First, doubling the vocabulary from 512 to 1,024 buys 16% fewer tokens; going further buys ~5%. Diminishing returns are steep. Second, **1,564 is a hard ceiling**: once every unique word in the corpus has collapsed to a single symbol there is nothing left to merge. Asking for `--vocab-size 4096` on this corpus quietly yields 1,564 ids, and the harness labels it by its real size.

### Throughput

Indicative, single-threaded, warm cache, on the same 428-character sample (order of magnitude only — per-call overhead dominates at this size and varies run to run):

| Tokenizer | Tokens/s (observed range) | MB/s |
| --- | ---: | ---: |
| mini-bpe (pure Python) | 1.1 – 1.7 M | ~2.3 – 3.1 |
| tiktoken `gpt2` | 1.0 – 1.1 M | ~3.3 – 3.6 |
| tiktoken `cl100k_base` | 0.4 – 0.9 M | ~0.9 – 3.4 |
| tiktoken `o200k_base` | 0.4 – 0.7 M | ~1.2 – 2.7 |

Pure Python keeping pace with Rust here is *not* a performance win — it is the fixed cost of crossing the Python/Rust boundary on a 433-byte input. On a megabyte of text, `tiktoken` wins by a wide margin. Anyone claiming otherwise has not measured it.

Reproduce all of the above:

```bash
python3 scripts/compare_tiktoken.py --model models/mini-bpe-1024.json --show-tokens  # main table + token split
python3 scripts/compare_tiktoken.py --vocab-size 512                                # trains on the fly
python3 scripts/compare_tiktoken.py --json                                          # machine-readable
```

---

## Command line

```
mini-bpe train  -i data/corpus.txt -o models/m.json [-v 1024] [--min-frequency 2] [--special '<|endoftext|>'] [-q]
mini-bpe encode -m models/m.json "text" [--tokens] [--json]      # text defaults to stdin
mini-bpe decode -m models/m.json 490 334 [--json]
mini-bpe info   -m models/m.json
```

`python3 -m minibpe ...` works without installing; `mini-bpe ...` works after `pip install -e .`.

```console
$ python3 -m minibpe info -m models/mini-bpe-1024.json
model:          models/mini-bpe-1024.json
vocab_size:     1024
base bytes:     256
merges:         768
special tokens: -
pattern:        's|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+
first merges:   b' '+b't', b' '+b'a', b'h'+b'e', b'i'+b'n', b'e'+b'r', b' t'+b'he', b' '+b's', b'e'+b'n'
last merges:    b' des'+b'er', b' des'+b'ig', b' deser'+b've', b' desig'+b'n'
```

---

## Model format

A model is a plain JSON file — human readable, diffable in review, safe to check into git, never pickled:

```json
{
  "format": "minibpe/1",
  "pattern": "'s|'t|...",
  "vocab_size": 1024,
  "special_tokens": [],
  "merges": [["IA==", "dA=="], ["IA==", "YQ=="]]
}
```

Merges are ordered (rank = index) and each side is base64-encoded bytes, so any byte value survives JSON. `Tokenizer.load` validates the format tag, recomputes every id from the merge list, and rejects a file whose declared `vocab_size` disagrees with its merges — a corrupted model fails loudly at load time instead of silently mis-encoding.

Ids in this format are **not stable across retraining**. Store text, tokens, or the model file itself; never persist ids as if they were portable between tokenizers.

---

## Tests

```bash
python3 -m unittest discover -s tests -v     # 26 tests, <1 s, no dependencies
```

The suite covers the properties that actually break tokenizers: exact round-trips for ASCII, accented Latin, CJK, emoji and whitespace-heavy text; empty input; ids always inside the vocabulary; learned merges never crossing a pre-tokenization boundary; deterministic training; early stopping on `min_frequency`; special tokens emitted only when allowed; save/load identity including specials and pattern; rejection of corrupt, mistyped and missing model files; and degraded (not exploded) decoding of a truncated multi-byte character.

---

## Where it breaks

This is a teaching-and-baseline implementation, not a drop-in replacement for `tiktoken`. The known failure modes, in rough order of how likely you are to hit them:

1. **Training is `O(merges × corpus)`.** Pair counts are recomputed from scratch each round. 7.7 KB trains in ~2 s; 10 MB with 8k merges would take hours. The fix is incremental pair counting with a lazily-validated heap — a well-scoped contribution that the tests can police by comparing counts against the naive path.
2. **Encoding rescans a piece once per applied merge.** Cost is `O(merges applied × piece length)`, so the pathological input is one enormous unbroken run in which many merges cascade (a 100 KB minified-JSON value, a base64 blob, a very long URL). The pre-tokenizer normally bounds piece length, and measured here `'a' * 100_000` — one 100 KB piece with essentially no applicable merges — encodes in ~0.1 s. The cache only helps when a piece *repeats*.
3. **The pre-tokenizer is ASCII-oriented.** GPT-2 uses `\p{L}`/`\p{N}`, which needs the third-party `regex` module; to stay dependency-free this regex lumps every non-ASCII character into one catch-all class. Non-Latin scripts therefore tokenize worse, and accented letters can be grouped with adjacent punctuation. There is no Unicode normalization (NFC/NFKC) and no case folding either.
4. **`vocab_size` is a target, not a promise.** Training stops when the best remaining pair falls below `min_frequency`, or when the corpus runs out of mergeable pairs. Check `tok.vocab_size` rather than assuming the number you asked for.
5. **Special tokens are opt-in.** `<|endoftext|>` in a prompt encodes as ordinary text unless you pass `allowed_special`. That is deliberate — it is also tiktoken's default, and making it implicit is how text smuggling starts.
6. **`decode(errors="replace")` is lossy on hostile input.** It exists so truncated model output does not crash a service. Use `decode_bytes` when you need the bytes exactly as they were.
7. **Nothing is thread-safe by contract.** The encode cache is a plain dict behind the GIL; concurrent writes will not corrupt it today, but that is an implementation detail, not an API promise.
8. **Greedy frequency merges only.** No unigram-LM pruning, no BPE-dropout, no domain weighting, no multilingual balancing, no vocabulary resizing.
9. **Not compatible with anything.** Different ids, different vocabulary, different merges than every production tokenizer. Compare statistics, never ids.

### How to break it properly

Loads of edge cases you can throw at it — these all pass today, so a failure is a real bug report:

```python
tok = Tokenizer.load("models/mini-bpe-1024.json")

tok.encode("")                       # []
tok.encode("\x00\x01\x02")             # control bytes, no crash
tok.encode("👨‍👩‍👧‍👦🇳🇬")                      # ZWJ emoji + flag sequences
tok.decode(tok.encode("a" * 100_000))  # one 100 KB piece: ~0.1 s here, see limit #2
tok.encode("x<|endoftext|>", allowed_special="all")  # no-op: this model reserves no specials
tok.decode(tok.decode_bytes([0]))      # raw byte route
Tokenizer.from_dict({"format": "minibpe/1", "merges": [["!!!", "AA=="]]})  # bad base64
```

A fuzz loop is a good first issue: generate random Unicode strings, assert `decode(encode(s)) == s` for every one, and file whatever fails.

---

## Project layout

```
minibpe/
  tokenizer.py        # Tokenizer: encode, decode, JSON persistence (336 lines)
  train.py            # the merge-learning loop (148 lines)
  cli.py              # train / encode / decode / info
  __main__.py         # python -m minibpe
data/
  corpus.txt          # 7.7 KB training text (original prose about tokenizers)
  sample.txt          # held-out comparison text, never trained on
models/
  mini-bpe-1024.json  # committed model: 256 bytes + 768 merges
scripts/
  compare_tiktoken.py # the benchmark harness
tests/
  test_minibpe.py     # 26 unittest cases, no dependencies
```

---

## Design decisions

**Bytes, not characters.** Character-level tokenizers need an `<unk>` fallback and break on novel scripts. Bytes make `decode(encode(x)) == x` universally true and let UTF-8 reassembly happen once, at the end.

**Pre-tokenization, not just merges.** Without it the merge table fills with cross-word joins and the vocabulary gets dramatically less useful. It also keeps encoding fast in practice, because pieces stay short.

**Plain JSON models.** A tokenizer is data. Pickle is a code-execution vector and a review blind spot; base64-in-JSON is neither.

**Deterministic tie-breaking.** Highest frequency wins; ties go to the lexicographically smaller byte pair. Same input, same model, every time — which is what makes the committed model diffable and the tests meaningful.

**Zero runtime dependencies.** The whole point is that you can read the algorithm. `tiktoken` is a benchmark reference, not a dependency.

**Honest README numbers.** The comparison table above includes a result the project loses. A benchmark that cannot show you a loss is marketing.

---

## Contributing

Issues and PRs are welcome. The most useful contributions right now:

- **Incremental pair counting** for training (see limitation #1), with a test asserting identical merges to the naive implementation.
- **A `regex`-based Unicode pre-tokenizer** behind an opt-in flag, so models can be trained with true `\p{L}` patterns without making `regex` mandatory.
- **A property/fuzz test** over random Unicode, ideally with a shrinking seed file in `tests/`.
- **Better decode-side stress tests** for truncated and adversarial id sequences.

Ground rules: keep `minibpe` dependency-free, keep every number in this README reproducible by a command printed in this README, and if a change makes the tokenizer worse on the sample, say so in the PR.

```bash
python3 -m unittest discover -s tests -v   # must stay green
python3 scripts/compare_tiktoken.py        # must still run
```

---

## References

- [Byte pair encoding — Wikipedia](https://en.wikipedia.org/wiki/Byte_pair_encoding)
- [Gage, "A New Algorithm for Data Compression", *The C Users Journal* 12(2), 1994](https://dl.acm.org/doi/10.5555/177910.177914) ([PDF scan](https://web.archive.org/web/20261021171202/https://www.derczynski.com/papers/archive/BPE_Gage.pdf))
- [Sennrich, Haddow & Birch, "Neural Machine Translation of Rare Words with Subword Units", ACL 2016](https://arxiv.org/abs/1508.07909)
- [Radford et al., "Language Models are Unsupervised Multitask Learners", OpenAI, 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [UTF-8 Everywhere](https://utf8everywhere.org/)

---

## License

MIT — see [LICENSE](LICENSE). The corpus and sample text in `data/` are original text written for this repository, so they carry the same license.

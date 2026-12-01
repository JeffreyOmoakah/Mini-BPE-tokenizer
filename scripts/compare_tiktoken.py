#!/usr/bin/env python3
"""Compare mini-bpe with production tokenizers via tiktoken.

This does not expect identical token ids — a toy model trained on one text file
cannot match cl100k_base. What it does compare:

* vocabulary size
* compression (bytes of UTF-8 input per token, and tokens per 100 characters)
* round-trip fidelity: ``decode(encode(text)) == text``
* throughput, measured on this machine, on the given text

Usage::

    python scripts/compare_tiktoken.py                       # train on data/corpus.txt
    python scripts/compare_tiktoken.py --vocab-size 2048
    python scripts/compare_tiktoken.py --model models/mini-bpe-1024.json
    python scripts/compare_tiktoken.py --text-file data/sample.txt --show-tokens
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minibpe import Tokenizer, train  # noqa: E402

DEFAULT_ENCODINGS = ("cl100k_base", "o200k_base", "gpt2")


def load_sample(path: str) -> Tuple[str, str]:
    """Return ``(text, label)`` for the text under test."""
    if path == "-":
        return sys.stdin.read(), "stdin"
    sample = Path(path)
    if not sample.is_absolute():
        sample = ROOT / sample
    return sample.read_text(encoding="utf-8"), str(sample.relative_to(ROOT))


def build_model(args: argparse.Namespace) -> Tuple[Tokenizer, str]:
    if args.model:
        model_path = Path(args.model)
        if not model_path.is_absolute():
            model_path = ROOT / model_path
        return Tokenizer.load(model_path), str(model_path.relative_to(ROOT))

    corpus_path = Path(args.corpus)
    if not corpus_path.is_absolute():
        corpus_path = ROOT / corpus_path
    corpus = corpus_path.read_text(encoding="utf-8")
    started = time.perf_counter()
    # min_frequency=1 so the requested vocabulary size is the size actually built,
    # which is what makes the comparison against a fixed tiktoken vocabulary fair.
    tokenizer = train(corpus, vocab_size=args.vocab_size, min_frequency=1)
    elapsed = time.perf_counter() - started
    label = f"mini-bpe ({tokenizer.vocab_size} vocab, trained in {elapsed:.1f}s)"
    return tokenizer, label


def measure(encode, decode, text: str, repeats: int) -> Dict[str, object]:
    """Encode once for stats, then time the fastest of ``repeats`` runs."""
    ids = encode(text)
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        encode(text)
        best = min(best, time.perf_counter() - started)
    throughput = len(text.encode("utf-8")) / best if best > 0 else float("inf")
    return {
        "ids": ids,
        "tokens": len(ids),
        "roundtrip": decode(ids) == text,
        "bytes_per_token": len(text.encode("utf-8")) / max(len(ids), 1),
        "chars_per_100": len(text) * 100 / max(len(ids), 1),
        "tokens_per_sec": len(ids) / best if best > 0 else float("inf"),
        "mb_per_sec": throughput / 1_000_000,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="data/corpus.txt", help="training text for mini-bpe")
    parser.add_argument("--vocab-size", type=int, default=1024, help="mini-bpe vocabulary size")
    parser.add_argument("--model", help="load a trained mini-bpe model instead of training")
    parser.add_argument("--text-file", default="data/sample.txt", help="text to compare on ('-' for stdin)")
    parser.add_argument("--encodings", nargs="+", default=list(DEFAULT_ENCODINGS), help="tiktoken encodings")
    parser.add_argument("--repeats", type=int, default=10, help="timing repetitions (fastest wins)")
    parser.add_argument("--show-tokens", action="store_true", help="print the first line's tokens for each tokenizer")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    try:
        import tiktoken
    except ImportError:
        print(
            "tiktoken is not installed. Install the comparison extra:\n"
            "    pip install 'mini-bpe[compare]'    # or: pip install tiktoken",
            file=sys.stderr,
        )
        return 2

    text, text_label = load_sample(args.text_file)
    mini, mini_label = build_model(args)
    repeats = max(1, args.repeats)

    rows: List[Tuple[str, int, Dict[str, object]]] = []
    rows.append((mini_label, mini.vocab_size, measure(mini.encode_ordinary, mini.decode, text, repeats)))

    skipped: List[str] = []
    for name in args.encodings:
        try:
            encoding = tiktoken.get_encoding(name)
        except Exception:
            skipped.append(name)
            continue
        rows.append(
            (
                f"tiktoken:{encoding.name}",
                encoding.n_vocab,
                measure(encoding.encode_ordinary, encoding.decode, text, repeats),
            )
        )

    if args.json:
        print(
            json.dumps(
                {
                    "text": {
                        "label": text_label,
                        "chars": len(text),
                        "bytes": len(text.encode("utf-8")),
                    },
                    "results": [
                        {
                            "tokenizer": label,
                            "vocab_size": vocab,
                            "tokens": stats["tokens"],
                            "bytes_per_token": round(float(stats["bytes_per_token"]), 3),
                            "chars_per_100_tokens": round(float(stats["chars_per_100"]), 1),
                            "roundtrip": stats["roundtrip"],
                            "tokens_per_sec": round(float(stats["tokens_per_sec"])),
                            "mb_per_sec": round(float(stats["mb_per_sec"]), 2),
                        }
                        for label, vocab, stats in rows
                    ],
                    "skipped": skipped,
                },
                indent=2,
            )
        )
        return 0

    print(f"\nComparison text: {text_label} ({len(text):,} chars, {len(text.encode('utf-8')):,} bytes)")
    print(f"{'tokenizer':<46}{'vocab':>8}{'tokens':>8}{'B/tok':>8}{'ch/100':>8}{'tok/s':>10}{'MB/s':>8}  roundtrip")
    print("-" * 106)
    for label, vocab, stats in rows:
        print(
            f"{label:<46}{vocab:>8,}{stats['tokens']:>8,}"
            f"{float(stats['bytes_per_token']):>8.2f}{float(stats['chars_per_100']):>8.1f}"
            f"{float(stats['tokens_per_sec']):>10,.0f}{float(stats['mb_per_sec']):>8.2f}  "
            f"{'ok' if stats['roundtrip'] else 'FAILED'}"
        )
    if skipped:
        print(f"\nskipped (not available): {', '.join(skipped)}")

    if args.show_tokens:
        first_line = next((line for line in text.splitlines() if line.strip()), "")
        print(f"\nFirst non-empty line: {first_line!r}")
        print(f"mini-bpe: {mini.token_labels(mini.encode_ordinary(first_line))}")
        for name in args.encodings:
            try:
                encoding = tiktoken.get_encoding(name)
            except Exception:
                continue
            ids = encoding.encode_ordinary(first_line)
            print(f"{encoding.name}: " + " ".join(f"{encoding.decode_single_token_bytes(i)!r}" for i in ids))

    print(
        "\nNote: with a ~1k vocabulary trained on one corpus, mini-bpe cannot beat "
        "a 100k-token production vocabulary on compression.\n"
        "The interesting number is how closely it tracks the same text with a "
        "vocabulary three orders of magnitude smaller."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

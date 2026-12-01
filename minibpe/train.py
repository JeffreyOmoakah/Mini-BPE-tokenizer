"""Trainer for the byte-level BPE tokenizer.

The algorithm is the textbook one, written out plainly:

1. Pre-tokenise the corpus and count how often each piece occurs.
2. Repeatedly count adjacent symbol pairs (weighted by piece frequency) and
   merge the most frequent pair.
3. Every merge is appended to the model; its rank is its index.

Complexity is ``O(num_merges * corpus_symbols)`` because pair counts are
recomputed from scratch each round. That is deliberately simple, and fast enough
for the few-megabyte corpora this project targets; see the README for the
upgrade path if you need more.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Dict, Iterable, List, Tuple

from .tokenizer import (
    BYTE_VOCAB_SIZE,
    DEFAULT_PATTERN,
    Tokenizer,
    _BYTE_SYMBOLS,
    pre_tokenize,
)

__all__ = ["train"]

Word = Tuple[bytes, ...]


def train(
    corpus: str,
    vocab_size: int = 1024,
    *,
    min_frequency: int = 2,
    special_tokens: Iterable[str] = (),
    pattern: str = DEFAULT_PATTERN,
    verbose: bool = False,
) -> Tokenizer:
    """Learn a :class:`~minibpe.tokenizer.Tokenizer` from ``corpus``.

    Parameters
    ----------
    corpus:
        Training text.
    vocab_size:
        Target total vocabulary, including the 256 base bytes and any special
        tokens. Training stops early if no pair occurs ``min_frequency`` times.
    min_frequency:
        Minimum weighted pair frequency required to keep merging. Raising it
        stops the run before it starts memorising rare junk.
    special_tokens:
        Extra tokens reserved above the learned vocabulary.
    pattern:
        Pre-tokenisation regex; must match whatever the tokenizer will use later.
    verbose:
        Print merge progress to stderr.
    """
    if not isinstance(corpus, str):
        raise TypeError(f"train() expects a str corpus, got {type(corpus).__name__}")

    specials = tuple(special_tokens)
    num_merges = vocab_size - BYTE_VOCAB_SIZE - len(specials)
    if num_merges < 0:
        raise ValueError(
            f"vocab_size must be at least {BYTE_VOCAB_SIZE + len(specials)} "
            f"(256 base bytes + {len(specials)} special tokens), got {vocab_size}"
        )
    if min_frequency < 1:
        raise ValueError("min_frequency must be >= 1")

    words = _count_pieces(corpus, pattern)
    if verbose:
        print(
            f"[minibpe] {len(corpus):,} chars -> {sum(len(w) for w in words):,} pieces, "
            f"{len(words):,} unique",
            file=__import__("sys").stderr,
        )

    merges: List[Tuple[bytes, bytes]] = []
    started = time.perf_counter()

    for round_no in range(num_merges):
        pair_counts: Counter = Counter()
        for word, count in words.items():
            for pair in zip(word, word[1:]):
                pair_counts[pair] += count
        if not pair_counts:
            if verbose:
                print("[minibpe] nothing left to merge", file=__import__("sys").stderr)
            break

        # Highest frequency wins; ties break on the pair's byte order so that a
        # given corpus and vocabulary size always produce the same model.
        best_pair, best_count = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if best_count < min_frequency:
            if verbose:
                print(
                    f"[minibpe] stopping: best pair occurs {best_count}x "
                    f"< min_frequency={min_frequency}",
                    file=__import__("sys").stderr,
                )
            break

        merges.append(best_pair)
        words = _apply_merge(words, best_pair)

        if verbose and (round_no % 100 == 0 or round_no == num_merges - 1):
            elapsed = time.perf_counter() - started
            print(
                f"[minibpe] merge {len(merges):>4}/{num_merges}: "
                f"{best_pair[0]!r} + {best_pair[1]!r} -> {best_pair[0] + best_pair[1]!r} "
                f"(freq={best_count:,}, {elapsed:.1f}s)",
                file=__import__("sys").stderr,
            )

    return Tokenizer(merges, pattern=pattern, special_tokens=specials)


def _count_pieces(corpus: str, pattern: str) -> Dict[Word, int]:
    """Count pre-tokenised pieces as tuples of single-byte symbols."""
    counts: Dict[Word, int] = Counter()
    for piece in pre_tokenize(corpus, pattern):
        counts[tuple(_BYTE_SYMBOLS[b] for b in piece.encode("utf-8"))] += 1
    return dict(counts)


def _apply_merge(words: Dict[Word, int], pair: Tuple[bytes, bytes]) -> Dict[Word, int]:
    """Replace every non-overlapping occurrence of ``pair`` in every word."""
    merged: Dict[Word, int] = {}
    left, right = pair
    for word, count in words.items():
        out: List[bytes] = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == left and word[i + 1] == right:
                out.append(left + right)
                i += 2
            else:
                out.append(word[i])
                i += 1
        key = tuple(out)
        merged[key] = merged.get(key, 0) + count
    return merged

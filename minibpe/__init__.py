"""mini-bpe: a small, readable, dependency-free byte-level BPE tokenizer.

>>> from minibpe import train, Tokenizer
>>> tok = train(open("data/corpus.txt", encoding="utf-8").read(), vocab_size=512)
>>> ids = tok.encode("the tokenizer learns merges")
>>> tok.decode(ids)
'the tokenizer learns merges'
"""

from __future__ import annotations

from .tokenizer import (
    BYTE_VOCAB_SIZE,
    DEFAULT_PATTERN,
    MODEL_FORMAT,
    Tokenizer,
    load,
    pre_tokenize,
)
from .train import train

__version__ = "0.1.0"

__all__ = [
    "BYTE_VOCAB_SIZE",
    "DEFAULT_PATTERN",
    "MODEL_FORMAT",
    "Tokenizer",
    "__version__",
    "load",
    "pre_tokenize",
    "train",
]

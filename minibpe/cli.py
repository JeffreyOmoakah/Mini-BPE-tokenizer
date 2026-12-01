"""Command-line interface: ``mini-bpe {train,encode,decode,info}``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .tokenizer import BYTE_VOCAB_SIZE, Tokenizer
from .train import train

DEFAULT_MODEL = "models/mini-bpe-1024.json"


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "train":
            return _cmd_train(args)
        if args.command == "encode":
            return _cmd_encode(args)
        if args.command == "decode":
            return _cmd_decode(args)
        if args.command == "info":
            return _cmd_info(args)
    except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-bpe",
        description="Train, inspect and use a byte-level BPE tokenizer.",
    )
    parser.add_argument("--version", action="version", version=f"mini-bpe {__version__}")
    sub = parser.add_subparsers(dest="command")

    t = sub.add_parser("train", help="learn merges from a text file")
    t.add_argument("-i", "--input", required=True, help="training text file (UTF-8)")
    t.add_argument("-o", "--out", default=DEFAULT_MODEL, help=f"model path (default: {DEFAULT_MODEL})")
    t.add_argument("-v", "--vocab-size", type=int, default=1024, help="target vocabulary size (default: 1024)")
    t.add_argument("--min-frequency", type=int, default=2, help="stop merging below this pair frequency (default: 2)")
    t.add_argument(
        "--special",
        action="append",
        default=[],
        metavar="TOKEN",
        help="reserve a special token, repeatable (e.g. --special '<|endoftext|>')",
    )
    t.add_argument("-q", "--quiet", action="store_true", help="suppress progress output")

    e = sub.add_parser("encode", help="encode text to token ids")
    e.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"model path (default: {DEFAULT_MODEL})")
    e.add_argument("text", nargs="*", help="text to encode (default: read stdin)")
    e.add_argument("--tokens", action="store_true", help="also show the token strings")
    e.add_argument("--json", action="store_true", help="output JSON")

    d = sub.add_parser("decode", help="decode token ids back to text")
    d.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"model path (default: {DEFAULT_MODEL})")
    d.add_argument("ids", nargs="+", type=int, help="token ids")
    d.add_argument("--json", action="store_true", help="output JSON")

    i = sub.add_parser("info", help="describe a model file")
    i.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"model path (default: {DEFAULT_MODEL})")

    return parser


def _cmd_train(args: argparse.Namespace) -> int:
    source = Path(args.input)
    if not source.exists():
        raise FileNotFoundError(f"no such input file: {source}")
    corpus = source.read_text(encoding="utf-8")
    if not corpus.strip():
        raise ValueError(f"input file is empty: {source}")

    tokenizer = train(
        corpus,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=args.special,
        verbose=not args.quiet,
    )
    tokenizer.save(args.out)

    sample = corpus[:2000]
    ids = tokenizer.encode(sample)
    ratio = len(sample.encode("utf-8")) / max(len(ids), 1)
    print(
        f"trained {len(tokenizer.merges)} merges -> vocab_size={tokenizer.vocab_size} "
        f"({ratio:.2f} bytes/token on the first 2000 chars)\nwrote {args.out}"
    )
    return 0


def _cmd_encode(args: argparse.Namespace) -> int:
    text = " ".join(args.text) if args.text else sys.stdin.read()
    tokenizer = Tokenizer.load(args.model)
    ids = tokenizer.encode(text)

    if args.json:
        import json

        payload = {"ids": ids}
        if args.tokens:
            payload["tokens"] = tokenizer.token_labels(ids)
        print(json.dumps(payload))
        return 0

    print(" ".join(str(i) for i in ids))
    if args.tokens:
        print(" ".join(tokenizer.token_labels(ids)))
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    tokenizer = Tokenizer.load(args.model)
    text = tokenizer.decode(args.ids)
    if args.json:
        import json

        print(json.dumps({"text": text}))
    else:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    tokenizer = Tokenizer.load(args.model)
    print(f"model:          {args.model}")
    print(f"vocab_size:     {tokenizer.vocab_size}")
    print(f"base bytes:     {BYTE_VOCAB_SIZE}")
    print(f"merges:         {len(tokenizer.merges)}")
    print(f"special tokens: {list(tokenizer.special_tokens) or '-'}")
    print(f"pattern:        {tokenizer.pattern}")
    if tokenizer.merges:
        first = tokenizer.merges[:8]
        print("first merges:   " + ", ".join(f"{a!r}+{b!r}" for a, b in first))
        last = tokenizer.merges[-4:]
        print("last merges:    " + ", ".join(f"{a!r}+{b!r}" for a, b in last))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""Byte-level byte-pair-encoding (BPE) tokenizer.

Design notes
------------
* Every text piece starts as raw UTF-8 **bytes**, so the base vocabulary is
  exactly 0..255. This is the same starting point as the GPT-2 / ``tiktoken``
  family, and it means:

      decode(encode(text)) == text        for every str, always

  There is no ``<unk>`` token and no failure mode for unseen scripts, emoji or
  invalid-looking byte soup.
* Text is pre-split with a regular expression *before* merging, so a learned
  merge can never span a word boundary, a digit boundary or a whitespace run.
  This is why a merge learned on ``"the"`` does not glue onto the next word.
* A trained model is plain JSON: the merge list, the special tokens and the
  pre-tokenisation pattern. No pickle, no code execution, no hidden state.
"""

from __future__ import annotations

import json
import re
from base64 import b64decode, b64encode
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

__all__ = [
    "BYTE_VOCAB_SIZE",
    "DEFAULT_PATTERN",
    "MODEL_FORMAT",
    "Tokenizer",
    "load",
    "pre_tokenize",
]

#: Number of single-byte symbols every model starts with.
BYTE_VOCAB_SIZE = 256

#: Version tag written into saved model files.
MODEL_FORMAT = "minibpe/1"

#: GPT-2-style pre-tokenisation pattern, written with the stdlib ``re`` module.
#:
#: GPT-2 itself uses ``\\p{L}`` / ``\\p{N}``, which require the third-party
#: ``regex`` package. To stay dependency-free this pattern is ASCII-oriented:
#: ASCII letters and digits keep their own character classes, and anything else
#: (accents, CJK, emoji, punctuation) lands in the catch-all class, where the
#: byte-level merge step can still learn over it.
DEFAULT_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?[A-Za-z]+"
    r"| ?[0-9]+"
    r"| ?[^\sA-Za-z0-9]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

_BYTE_SYMBOLS: Tuple[bytes, ...] = tuple(bytes([i]) for i in range(BYTE_VOCAB_SIZE))


def pre_tokenize(text: str, pattern: str = DEFAULT_PATTERN) -> List[str]:
    """Split ``text`` into the pieces that BPE is allowed to merge inside.

    A merge learned inside one piece can never cross into another, which is what
    keeps whitespace and punctuation handling sane.
    """
    return [chunk for chunk in re.findall(pattern, text) if chunk]


class Tokenizer:
    """A byte-level BPE tokenizer.

    Parameters
    ----------
    merges:
        Ordered ``(left, right)`` byte pairs. Rank is the position in the list,
        so earlier merges win when two are applicable at the same spot.
    pattern:
        Pre-tokenisation regex. Keep the default unless you know why not: a
        tokenizer can only be encoded with the pattern it was trained with.
    special_tokens:
        Extra tokens (for example ``"<|endoftext|>"``) that get ids above the
        learned vocabulary and are emitted whole by :meth:`encode` when they are
        explicitly allowed.
    """

    def __init__(
        self,
        merges: Iterable[Sequence[bytes]],
        pattern: str = DEFAULT_PATTERN,
        special_tokens: Iterable[str] = (),
    ) -> None:
        self.pattern = pattern
        self._split_re = re.compile(pattern)
        self.merges: List[Tuple[bytes, bytes]] = [
            (bytes(left), bytes(right)) for left, right in merges
        ]
        #: ``(left, right) -> rank``; lower rank means the merge was learned earlier.
        self.ranks: Dict[Tuple[bytes, bytes], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

        self.vocab: Dict[bytes, int] = {sym: i for i, sym in enumerate(_BYTE_SYMBOLS)}
        for i, (left, right) in enumerate(self.merges):
            self.vocab.setdefault(left + right, BYTE_VOCAB_SIZE + i)

        base = BYTE_VOCAB_SIZE + len(self.merges)
        self.special_tokens: Dict[str, int] = {
            token: base + i for i, token in enumerate(special_tokens)
        }

        #: ``id -> bytes`` for vocabulary tokens, ``id -> str`` for special tokens.
        self.inverse: Dict[int, object] = {i: sym for sym, i in self.vocab.items()}
        self.inverse.update({i: token for token, i in self.special_tokens.items()})

        self._cache: Dict[bytes, Tuple[bytes, ...]] = {}

    # -- introspection -----------------------------------------------------

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (
            f"Tokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self.merges)}, "
            f"special_tokens={len(self.special_tokens)})"
        )

    @property
    def vocab_size(self) -> int:
        """Number of ids: 256 base bytes + learned merges + special tokens."""
        return BYTE_VOCAB_SIZE + len(self.merges) + len(self.special_tokens)

    def token_bytes(self, ids: Sequence[int]) -> List[bytes]:
        """Return the raw bytes behind each id (special tokens are UTF-8 encoded)."""
        out: List[bytes] = []
        for token_id in ids:
            if token_id not in self.inverse:
                raise KeyError(f"id {token_id} is not in the vocabulary")
            value = self.inverse[token_id]
            out.append(value if isinstance(value, bytes) else value.encode("utf-8"))
        return out

    def token_labels(self, ids: Sequence[int]) -> List[str]:
        """Human-readable tokens: ``b'hello'`` style for bytes, plain for specials."""
        labels: List[str] = []
        for token_id in ids:
            value = self.inverse.get(token_id)
            if value is None:
                labels.append(f"<invalid:{token_id}>")
            elif isinstance(value, bytes):
                labels.append(repr(value))
            else:
                labels.append(value)
        return labels

    # -- encoding ----------------------------------------------------------

    def encode(self, text: str, allowed_special: "str | Iterable[str]" = "none") -> List[int]:
        """Encode ``text`` into token ids.

        ``allowed_special`` controls whether ``<|...|>`` markers are treated as
        special tokens (``"all"`` / an explicit collection) or as ordinary text
        (``"none"``, the default — this is also tiktoken's default).
        """
        if not isinstance(text, str):
            raise TypeError(f"encode() expects str, got {type(text).__name__}")
        if not text:
            return []

        allowed = self._resolve_special(allowed_special)
        ids: List[int] = []
        for chunk, is_special in self._split_specials(text, allowed):
            if is_special:
                ids.append(self.special_tokens[chunk])
                continue
            for piece in self._split_re.findall(chunk):
                if not piece:
                    continue
                for symbol in self._bpe(piece.encode("utf-8")):
                    ids.append(self.vocab[symbol])
        return ids

    def encode_ordinary(self, text: str) -> List[int]:
        """Encode ``text`` treating every special token as ordinary text."""
        return self.encode(text, allowed_special="none")

    def _resolve_special(self, allowed_special: "str | Iterable[str]") -> Tuple[str, ...]:
        if allowed_special is None or allowed_special == "none":
            return ()
        if allowed_special == "all":
            return tuple(sorted(self.special_tokens, key=len, reverse=True))
        if isinstance(allowed_special, str):
            requested = (allowed_special,)
        else:
            requested = tuple(allowed_special)
        unknown = [token for token in requested if token not in self.special_tokens]
        if unknown:
            raise ValueError(f"unknown special tokens: {unknown!r}")
        # Longest first, so "<|a|><|a|>" style prefixes cannot shadow each other.
        return tuple(sorted(requested, key=len, reverse=True))

    def _split_specials(
        self, text: str, allowed: Iterable[str]
    ) -> Iterator[Tuple[str, bool]]:
        allowed = tuple(allowed)
        if not allowed:
            yield text, False
            return
        allowed_set = set(allowed)
        split_pattern = "(" + "|".join(re.escape(token) for token in allowed) + ")"
        for part in re.split(split_pattern, text):
            if not part:
                continue
            yield part, part in allowed_set

    def _bpe(self, piece: bytes) -> Tuple[bytes, ...]:
        """Apply learned merges to one pre-tokenised piece (lowest rank first)."""
        cached = self._cache.get(piece)
        if cached is not None:
            return cached

        parts: List[bytes] = [bytes([b]) for b in piece]
        while len(parts) > 1:
            best_rank = None
            best_at = -1
            for i in range(len(parts) - 1):
                rank = self.ranks.get((parts[i], parts[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_at = i
            if best_at < 0:
                break
            parts[best_at : best_at + 2] = [parts[best_at] + parts[best_at + 1]]

        result = tuple(parts)
        self._cache[piece] = result
        return result

    # -- decoding ----------------------------------------------------------

    def decode_bytes(self, ids: Sequence[int]) -> bytes:
        """Concatenate the raw bytes for ``ids`` without any UTF-8 decoding."""
        out = bytearray()
        for token_id in ids:
            if token_id not in self.inverse:
                raise KeyError(f"id {token_id} is not in the vocabulary")
            value = self.inverse[token_id]
            out += value if isinstance(value, bytes) else value.encode("utf-8")
        return bytes(out)

    def decode(self, ids: Sequence[int], errors: str = "replace") -> str:
        """Decode ``ids`` back into text.

        ``errors`` is passed to :meth:`bytes.decode`. UTF-8 sequences split
        across token boundaries are reassembled before decoding, so round trips
        are exact; ``errors`` only matters for hand-crafted or truncated id lists.
        """
        return self.decode_bytes(ids).decode("utf-8", errors=errors)

    # -- persistence -------------------------------------------------------

    def to_dict(self) -> dict:
        """Model as a JSON-serialisable dict (bytes are base64 encoded)."""
        return {
            "format": MODEL_FORMAT,
            "pattern": self.pattern,
            "vocab_size": self.vocab_size,
            "special_tokens": list(self.special_tokens.items()),
            "merges": [[_b64(left), _b64(right)] for left, right in self.merges],
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "Tokenizer":
        """Rebuild a tokenizer from :meth:`to_dict` output, validating as it goes."""
        if data.get("format") != MODEL_FORMAT:
            raise ValueError(
                f"unsupported model format {data.get('format')!r}; "
                f"expected {MODEL_FORMAT!r}"
            )
        merges = [
            (_unb64(str(left)), _unb64(str(right)))
            for left, right in data.get("merges", [])
        ]
        specials: List[str] = []
        expected = BYTE_VOCAB_SIZE + len(merges)
        for token, token_id in data.get("special_tokens", []):
            if token_id != expected + len(specials):
                raise ValueError(
                    f"special token {token!r} has id {token_id}, "
                    f"expected {expected + len(specials)}"
                )
            specials.append(str(token))

        tokenizer = cls(merges, pattern=str(data.get("pattern") or DEFAULT_PATTERN), special_tokens=specials)
        declared = data.get("vocab_size")
        if declared is not None and declared != tokenizer.vocab_size:
            raise ValueError(
                f"model declares vocab_size={declared} but has {tokenizer.vocab_size} ids"
            )
        return tokenizer

    def save(self, path: "str | Path") -> None:
        """Write the model to ``path`` as JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: "str | Path") -> "Tokenizer":
        """Read a model written by :meth:`save`."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(
                f"no model at {source}; train one first, e.g. "
                f"`mini-bpe train -i data/corpus.txt -o {source}`"
            )
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))


def load(path: "str | Path") -> Tokenizer:
    """Convenience wrapper around :meth:`Tokenizer.load`."""
    return Tokenizer.load(path)


def _b64(raw: bytes) -> str:
    return b64encode(raw).decode("ascii")


def _unb64(text: str) -> bytes:
    try:
        return b64decode(text.encode("ascii"), validate=True)
    except Exception as exc:  # pragma: no cover - defensive
        raise ValueError(f"invalid base64 in model file: {text!r}") from exc

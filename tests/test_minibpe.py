"""Tests for the mini-bpe tokenizer and trainer.

Run with::

    python -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from minibpe import Tokenizer, train
from minibpe.tokenizer import BYTE_VOCAB_SIZE, DEFAULT_PATTERN

CORPUS = (
    "the tokenizer sees text. the tokenizer learns merges.\n"
    "a byte pair encoding tokenizer merges the most common pair.\n"
    "the model reads tokens and writes tokens. tokens tokens tokens.\n"
) * 4


class EncodeDecodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = train(CORPUS, vocab_size=300)

    def test_roundtrip_plain_text(self):
        text = "the tokenizer sees text and learns merges"
        self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_roundtrip_empty_string(self):
        self.assertEqual(self.tok.encode(""), [])
        self.assertEqual(self.tok.decode([]), "")

    def test_roundtrip_unicode_and_emoji(self):
        text = "café — naïve résumé, 日本語, 🎉🚀, ğüşiöç"
        ids = self.tok.encode(text)
        self.assertEqual(self.tok.decode(ids), text)
        # Byte-level means no unknown tokens, even for scripts never seen.
        self.assertNotIn(256 + len(self.tok.merges), ids)

    def test_roundtrip_whitespace_heavy(self):
        text = "line one\n\n    indented code\n\t\ttabs\tand spaces   \n"
        self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_ids_are_in_vocabulary(self):
        ids = self.tok.encode("anything at all, really")
        self.assertTrue(all(0 <= i < self.tok.vocab_size for i in ids))

    def test_trained_model_compresses(self):
        text = "the tokenizer sees text. the tokenizer learns merges."
        raw = len(text.encode("utf-8"))
        self.assertLess(len(self.tok.encode(text)), raw)

    def test_encode_rejects_non_str(self):
        with self.assertRaises(TypeError):
            self.tok.encode(b"bytes are not text")

    def test_decode_rejects_unknown_id(self):
        with self.assertRaises(KeyError):
            self.tok.decode([self.tok.vocab_size + 999])

    def test_decode_of_truncated_bytes_does_not_raise(self):
        # A model can be truncated mid-character; decoding must degrade, not explode.
        ids = self.tok.encode("日本語")
        text = self.tok.decode(ids[:-1])
        self.assertIsInstance(text, str)
        self.assertEqual(self.tok.decode_bytes(ids[:-1]), "日本語".encode("utf-8")[:-1])

    def test_encode_is_greedy_by_rank(self):
        # Encoding the same string twice must give identical ids (no state leaks).
        text = "the tokenizer merges the most common pair"
        self.assertEqual(self.tok.encode(text), self.tok.encode(text))


class TrainTest(unittest.TestCase):
    def test_vocab_size_matches_request(self):
        # A large synthetic corpus has plenty of pairs left, so the target is
        # reached exactly rather than stopping early.
        syllables = ["ka", "lo", "mi", "ne", "ru", "sa", "ti", "vo"]
        diverse = " ".join(a + b + c for a in syllables for b in syllables for c in syllables)
        tok = train(diverse, vocab_size=300, min_frequency=1)
        self.assertEqual(tok.vocab_size, 300)
        self.assertEqual(len(tok.merges), 300 - BYTE_VOCAB_SIZE)

    def test_vocab_size_is_an_upper_bound(self):
        # Small corpora run out of frequent pairs before the target is reached.
        tok = train(CORPUS, vocab_size=400)
        self.assertLessEqual(tok.vocab_size, 400)
        self.assertEqual(tok.vocab_size, BYTE_VOCAB_SIZE + len(tok.merges))
        self.assertEqual(len(tok), tok.vocab_size)

    def test_training_is_deterministic(self):
        a = train(CORPUS, vocab_size=280)
        b = train(CORPUS, vocab_size=280)
        self.assertEqual(a.merges, b.merges)

    def test_min_frequency_stops_early(self):
        tok = train("abababab cd cd cd", vocab_size=512, min_frequency=50)
        self.assertLess(len(tok.merges), 512 - BYTE_VOCAB_SIZE)

    def test_vocab_size_too_small_is_rejected(self):
        with self.assertRaises(ValueError):
            train(CORPUS, vocab_size=100)

    def test_special_tokens_are_reserved(self):
        tok = train(CORPUS, vocab_size=300, special_tokens=["<|endoftext|>"])
        self.assertEqual(tok.vocab_size, 300)
        self.assertEqual(tok.special_tokens["<|endoftext|>"], 299)
        self.assertEqual(len(tok.merges), 300 - BYTE_VOCAB_SIZE - 1)


class SpecialTokenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = train(CORPUS, vocab_size=300, special_tokens=["<|endoftext|>", "<|pad|>"])

    def test_special_ignored_by_default(self):
        text = "a<|endoftext|>b"
        ids = self.tok.encode(text)
        self.assertNotIn(self.tok.special_tokens["<|endoftext|>"], ids)
        self.assertEqual(self.tok.decode(ids), text)

    def test_special_emitted_when_allowed(self):
        ids = self.tok.encode("a<|endoftext|>b", allowed_special="all")
        self.assertIn(self.tok.special_tokens["<|endoftext|>"], ids)
        self.assertEqual(self.tok.decode(ids), "a<|endoftext|>b")

    def test_unknown_special_is_rejected(self):
        with self.assertRaises(ValueError):
            self.tok.encode("x", allowed_special={"<|nope|>"})


class PersistenceTest(unittest.TestCase):
    def test_save_load_roundtrip(self):
        tok = train(CORPUS, vocab_size=290, special_tokens=["<|endoftext|>"])
        text = "the tokenizer saves and loads, café included 🎉"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "model.json"
            tok.save(path)
            loaded = Tokenizer.load(path)
            self.assertEqual(loaded.merges, tok.merges)
            self.assertEqual(loaded.pattern, tok.pattern)
            self.assertEqual(loaded.special_tokens, tok.special_tokens)
            self.assertEqual(loaded.vocab_size, tok.vocab_size)
            self.assertEqual(loaded.encode(text), tok.encode(text))
            self.assertEqual(loaded.decode(loaded.encode(text)), text)

    def test_model_file_is_human_readable_json(self):
        tok = train(CORPUS, vocab_size=270)
        data = json.loads(json.dumps(tok.to_dict()))
        self.assertEqual(data["format"], "minibpe/1")
        self.assertIn("pattern", data)
        self.assertTrue(all(isinstance(pair, list) and len(pair) == 2 for pair in data["merges"]))

    def test_bad_format_is_rejected(self):
        with self.assertRaises(ValueError):
            Tokenizer.from_dict({"format": "something-else", "merges": []})

    def test_vocab_size_mismatch_is_rejected(self):
        payload = train(CORPUS, vocab_size=260).to_dict()
        payload["vocab_size"] = 99999
        with self.assertRaises(ValueError):
            Tokenizer.from_dict(payload)

    def test_missing_file_error_is_helpful(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            Tokenizer.load("models/definitely-not-here.json")
        self.assertIn("train one first", str(ctx.exception))


class PreTokenizeTest(unittest.TestCase):
    def test_pieces_never_span_boundaries(self):
        from minibpe import pre_tokenize

        pieces = pre_tokenize("hello world, 42!")
        self.assertEqual(pieces, ["hello", " world", ",", " 42", "!"])

    def test_merges_never_span_piece_boundaries(self):
        text = "the quick brown fox jumps over the lazy dog. " * 30
        tok = train(text, vocab_size=BYTE_VOCAB_SIZE + 40, min_frequency=1)
        self.assertTrue(tok.merges)
        for left, right in tok.merges:
            # Gluing a letter to a following space would mean a pair was counted
            # across a pre-tokenisation boundary, which must never happen.
            self.assertFalse(
                left[-1:].isalpha() and right[:1] == b" ",
                f"cross-boundary merge: {left!r} + {right!r}",
            )
        self.assertEqual(tok.decode(tok.encode("the quick brown fox")), "the quick brown fox")


if __name__ == "__main__":
    unittest.main()

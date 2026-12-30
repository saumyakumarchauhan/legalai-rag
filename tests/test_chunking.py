"""Run from the project folder: python -m unittest discover tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunking import CHUNK_OVERLAP, CHUNK_SIZE, chunk_text  # noqa: E402


def shared(a, b):
    """Length of the longest end of `a` that `b` starts with."""
    return next((n for n in range(min(len(a), len(b)), 0, -1) if a.endswith(b[:n])), 0)


class ChunkTextTest(unittest.TestCase):
    def setUp(self):
        self.sentences = [f"Clause {i} says that the tenant shall pay the rent on day {i}." for i in range(400)]
        self.text = " ".join(self.sentences)

    def test_empty_text_gives_one_empty_chunk(self):
        self.assertEqual(chunk_text(""), [""])
        self.assertEqual(chunk_text(" \n "), [""])

    def test_short_text_is_one_chunk(self):
        self.assertEqual(chunk_text("One. Two."), ["One. Two."])

    def test_no_chunk_is_longer_than_the_limit(self):
        for text in (self.text, "word " * 2000, "x" * 3000):
            self.assertLessEqual(max(map(len, chunk_text(text))), CHUNK_SIZE)

    def test_overlap_is_counted_in_characters(self):
        chunks = chunk_text(self.text)
        for a, b in zip(chunks, chunks[1:]):
            self.assertGreater(shared(a, b), 0)
            self.assertLessEqual(shared(a, b), CHUNK_OVERLAP)
        # 10 whole sentences used to be repeated, which embedded a long document about 10 times
        self.assertLess(sum(map(len, chunks)), 1.4 * len(self.text))

    def test_every_sentence_is_whole_in_some_chunk(self):
        chunks = chunk_text(self.text)
        for sentence in self.sentences:
            self.assertTrue(any(sentence in c for c in chunks), sentence)

    def test_long_sentence_is_split_between_words_with_overlap(self):
        words = [f"word{i}" for i in range(500)]
        chunks = chunk_text(" ".join(words))
        self.assertGreater(len(chunks), 1)
        self.assertEqual({w for c in chunks for w in c.split()}, set(words))
        for a, b in zip(chunks, chunks[1:]):
            self.assertGreater(shared(a, b), 0)

    def test_hindi_sentences_end_at_the_danda(self):
        sentence = "यह अनुबंध दिल्ली में किया गया है।"
        chunks = chunk_text(" ".join([sentence] * 200))
        self.assertGreater(len(chunks), 10)
        self.assertTrue(all(c.endswith("।") for c in chunks))

    def test_zero_overlap_repeats_nothing(self):
        self.assertEqual(" ".join(chunk_text(self.text, overlap=0)), self.text)

    def test_overlap_must_fit_in_a_chunk(self):
        for overlap in (-1, 100, 99):
            with self.assertRaises(ValueError):
                chunk_text("text", chunk_size=100, overlap=overlap)


if __name__ == "__main__":
    unittest.main()

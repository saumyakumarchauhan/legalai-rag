"""Splits a document into overlapping chunks for embedding. No heavy imports, so it is quick to test."""
import re
import textwrap
from typing import List

CHUNK_SIZE = 500      # characters, never exceeded
CHUNK_OVERLAP = 100   # characters repeated from the end of the previous chunk

# "।" and "॥" end a sentence in Hindi and other Indian languages.
_SENTENCE_END = re.compile(r"(?<=[.!?।॥])\s+")


def _tail(text: str, size: int) -> str:
    """The last whole words of `text`, at most `size` characters."""
    if size <= 0:
        return ""
    if len(text) <= size:
        return text
    tail = text[-size:]
    if not text[-size - 1].isspace():
        tail = tail.partition(" ")[2]     # starts inside a word: drop the cut word
    return tail.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split `text` at sentence ends into chunks of at most `chunk_size` characters.

    Each chunk starts with up to `overlap` characters from the end of the one before it. A sentence too
    long for a chunk (tables, legal clauses, text without punctuation) is split between words."""
    if not 0 <= overlap < chunk_size - 1:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size - 1")
    text = text.strip()
    if not text:
        return [""]

    pieces: List[str] = []
    for sentence in _SENTENCE_END.split(text):
        if len(sentence) <= chunk_size:
            pieces.append(sentence)
        else:                             # leave room for the overlap and the space after it
            pieces.extend(textwrap.wrap(sentence, chunk_size - overlap - 1, break_on_hyphens=False))

    chunks: List[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 1 + len(piece) > chunk_size:
            chunks.append(current)
            current = _tail(current, min(overlap, chunk_size - len(piece) - 1))
        current = f"{current} {piece}" if current else piece
    chunks.append(current)
    return chunks

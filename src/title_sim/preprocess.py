"""Deterministic title normalization, jieba segmentation and stopword removal."""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import jieba

jieba.setLogLevel(logging.WARNING)


@dataclass(frozen=True)
class ProcessedTitle:
    raw_title: str
    normalized_text: str
    tokens: tuple[str, ...]
    removed_stopwords: tuple[str, ...]


def normalize_for_edit(raw_title: str) -> str:
    """Keep letters/digits/Han characters, case-fold Latin text, remove layout noise."""
    normalized = unicodedata.normalize("NFKC", raw_title).casefold()
    return "".join(char for char in normalized if char.isalnum())


class TextProcessor:
    def __init__(self, stopwords: set[str]):
        self.stopwords = frozenset(word.casefold() for word in stopwords)

    @staticmethod
    def read_word_list(path: Path) -> set[str]:
        words: set[str] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            word = line.strip()
            if word and not word.startswith("#"):
                words.add(word)
        return words

    @classmethod
    def from_files(cls, base_path: Path, domain_path: Path) -> "TextProcessor":
        return cls(cls.read_word_list(base_path) | cls.read_word_list(domain_path))

    def process(self, raw_title: str) -> ProcessedTitle:
        normalized = unicodedata.normalize("NFKC", raw_title).casefold()
        edit_text = normalize_for_edit(raw_title)
        spaced = "".join(char if char.isalnum() else " " for char in normalized)
        spaced = re.sub(r"\s+", " ", spaced).strip()
        kept: list[str] = []
        removed: list[str] = []
        for token in jieba.cut(spaced):
            token = token.strip()
            if not token:
                continue
            if token in self.stopwords:
                removed.append(token)
            elif token.isdigit() or (token.isascii() and len(token) == 1):
                continue
            else:
                kept.append(token)
        return ProcessedTitle(raw_title, edit_text, tuple(kept), tuple(removed))


def tokens_to_document(tokens: tuple[str, ...] | list[str]) -> str:
    """Create the whitespace document consumed by TfidfVectorizer."""
    return " ".join(tokens)

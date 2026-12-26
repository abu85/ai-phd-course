"""
Searching by meaning instead of by words (session 8, exercise 8.5).

`retrieval.py` matches words. A question that says "warnings" cannot match a
paragraph that says "forecast". This file groups words that appear in the same
paragraphs, so the two can match anyway.

The method is latent semantic analysis: the passage-by-term table is cut down
to `components` directions with a singular value decomposition, and passages
and questions are compared in that smaller space. Modern systems use a neural
network to produce the vectors instead. The idea is the same, and so is the
cost: the match is no longer traceable to a shared word.

Needs NumPy. The R version (code/R/meaning.R) gives the same scores.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .retrieval import INDEX, Passage, terms

COMPONENTS = 16  # how many directions to keep; exercise 8.5 asks you to change it
MIN_SCORE = 0.15


class MeaningIndex:
    def __init__(self, components: int = COMPONENTS):
        self.vocabulary = sorted({term for vector in INDEX.vectors for term in vector})
        self.position = {term: i for i, term in enumerate(self.vocabulary)}
        table = np.zeros((len(INDEX.passages), len(self.vocabulary)))
        for row, vector in enumerate(INDEX.vectors):
            for term, weight in vector.items():
                table[row, self.position[term]] = weight
        left, strength, right = np.linalg.svd(table, full_matrices=False)
        self.components = min(components, len(strength))
        self.directions = right[:self.components]
        self.passages = self._unit(left[:, :self.components] * strength[:self.components])

    @staticmethod
    def _unit(matrix):
        return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-12)

    def search(self, question: str, k: int = 3) -> list[tuple[Passage, float]]:
        query = np.zeros(len(self.vocabulary))
        for term, weight in INDEX._weight(Counter(terms(question))).items():
            if term in self.position:
                query[self.position[term]] = weight
        scores = self.passages @ self._unit(self.directions @ query)
        order = sorted(range(len(scores)), key=lambda i: (-round(float(scores[i]), 10), INDEX.passages[i].source))
        return [(INDEX.passages[i], float(scores[i])) for i in order[:k]]

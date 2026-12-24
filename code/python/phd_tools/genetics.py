"""
A small DNA language model, written out in full (session 7).

Large genomic models such as Evo 2 and PlantCAD2 are trained to predict the
next base from the bases before it. A variant is then scored by how much it
lowers the likelihood of the sequence:

    score = log P(sequence with the variant) - log P(reference sequence)

A strongly negative score means the model finds the variant surprising, which
often means the position matters. This file does exactly that with a model you
can read: the probability of a base depends on the `order` bases before it.
The R version (code/R/genetics.R) gives identical numbers.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from math import log

from . import DATA_DIR

GENETICS_DIR = DATA_DIR / "genetics"
BASES = "ACGT"


def read_fasta(path=GENETICS_DIR / "gene_family.fasta") -> dict[str, str]:
    sequences, name = {}, None
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:]
            sequences[name] = ""
        elif name:
            sequences[name] += line.upper()
    return sequences


def read_variants(path=GENETICS_DIR / "variants.csv") -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class DNALanguageModel:
    """Predicts a base from the `order` bases before it.

    counts[context][base] is how often that base followed that context in the
    training sequences. add_one smoothing keeps unseen combinations possible,
    which matters because 4^order contexts is already a lot for 60 sequences.
    """

    def __init__(self, order: int = 4, add_one: float = 1.0):
        self.order, self.add_one = order, add_one
        self.counts: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(BASES, 0.0))

    def train(self, sequences) -> "DNALanguageModel":
        for sequence in sequences:
            padded = "A" * self.order + sequence
            for i in range(self.order, len(padded)):
                self.counts[padded[i - self.order:i]][padded[i]] += 1
        return self

    def log_probability(self, sequence: str) -> float:
        """Natural log of the probability this model gives to the whole sequence."""
        total, padded = 0.0, "A" * self.order + sequence
        for i in range(self.order, len(padded)):
            counts = self.counts[padded[i - self.order:i]]
            seen = sum(counts.values()) + self.add_one * len(BASES)
            total += log((counts[padded[i]] + self.add_one) / seen)
        return total

    def score_variant(self, sequence: str, position: int, alternative: str, window: int = 60) -> float:
        """Change in log-likelihood when one base is replaced. Negative means surprising.

        position is 1-based. Only `window` bases on each side are scored, which is
        enough here and is what makes the calculation quick.
        """
        i = position - 1
        start, stop = max(0, i - window), min(len(sequence), i + window + 1)
        mutated = sequence[:i] + alternative + sequence[i + 1:]
        return self.log_probability(mutated[start:stop]) - self.log_probability(sequence[start:stop])


def conservation(sequences: dict[str, str], focal: str, position: int) -> float:
    """The simplest baseline: the share of the other species that carry the focal base."""
    i = position - 1
    others = [s for name, s in sequences.items() if name != focal]
    return sum(s[i] == sequences[focal][i] for s in others) / len(others)


def auc(scores: list[float], is_deleterious: list[bool]) -> float:
    """Probability that a deleterious variant scores lower than a benign one.

    0.5 is guessing and 1.0 is perfect. Ties count as half, and the calculation
    uses ranks, so it does not care about the scale of the scores.
    """
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks, i = [0.0] * len(scores), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    n_bad = sum(is_deleterious)
    n_good = len(scores) - n_bad
    if not n_bad or not n_good:
        raise ValueError("Both deleterious and benign variants are needed.")
    rank_sum = sum(r for r, bad in zip(ranks, is_deleterious) if bad)
    return 1 - (rank_sum - n_bad * (n_bad + 1) / 2) / (n_bad * n_good)

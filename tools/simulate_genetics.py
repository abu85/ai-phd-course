"""Create the simulated gene family in data/genetics/. Run: python tools/simulate_genetics.py

One protein-coding gene of 200 codons in 60 related species.
- 40% of codons are conserved: they usually keep the same amino acid, but a few
  species change it anyway, so cross-species agreement is high and not perfect
- 12% of the variable codons are hidden functional sites: they matter for the
  protein, yet they look ordinary across species
- species_00 is the focal species; the others are its relatives

Variants are single-base changes in the focal sequence, labelled from the
simulation: deleterious if they create a stop codon, or change an amino acid at
a conserved codon or at a hidden functional site. Everything else is benign.
"""

import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "data" / "genetics"
N_SPECIES, N_CODONS, CONSERVED_SHARE, N_VARIANTS = 60, 200, 0.40, 150
HIDDEN_SHARE = 0.30      # variable codons that still matter for the protein
ESCAPE_RATE = 0.08       # conserved codons do change amino acid in a few species
BASES = "ACGT"
CODONS = [a + b + c for a in BASES for b in BASES for c in BASES]
STOPS = {"TAA", "TAG", "TGA"}
CODE = {}  # standard genetic code, written out so the data need no other package
for codon, aa in zip(
    CODONS,
    "KNKNTTTTRSRSIIMIQHQHPPPPRRRRLLLLEDEDAAAAGGGGVVVV*Y*YSSSS*CWCLFLF",
):
    CODE[codon] = aa
SENSE = [c for c in CODONS if c not in STOPS]
rng = np.random.default_rng(2027)


def translate(seq):
    return "".join(CODE[seq[i:i + 3]] for i in range(0, len(seq), 3))


def mutate_codon(codon, keep_amino_acid):
    """Draw a new codon: either any codon for the same amino acid, or any sense codon."""
    aa = CODE[codon]
    pool = [c for c in SENSE if CODE[c] == aa] if keep_amino_acid else SENSE
    return str(rng.choice(pool))


conserved = rng.random(N_CODONS) < CONSERVED_SHARE
hidden = (~conserved) & (rng.random(N_CODONS) < HIDDEN_SHARE)
ancestor = [str(rng.choice(SENSE)) for _ in range(N_CODONS)]

species = {}
for s in range(N_SPECIES):
    codons = []
    for i, codon in enumerate(ancestor):
        if conserved[i]:
            if rng.random() < ESCAPE_RATE:
                codons.append(mutate_codon(codon, False))
            else:
                codons.append(mutate_codon(codon, True) if rng.random() < 0.25 else codon)
        else:
            codons.append(mutate_codon(codon, rng.random() < 0.3) if rng.random() < 0.65 else codon)
    species[f"species_{s:02d}"] = "".join(codons)

focal_name = "species_00"
focal = species[focal_name]

rows, seen = [], set()
while len(rows) < N_VARIANTS:
    pos = int(rng.integers(0, len(focal)))          # 0-based position in the focal sequence
    new_base = str(rng.choice([b for b in BASES if b != focal[pos]]))
    if (pos, new_base) in seen:
        continue
    seen.add((pos, new_base))
    codon_index = pos // 3
    old_codon = focal[codon_index * 3:codon_index * 3 + 3]
    new_codon = old_codon[:pos % 3] + new_base + old_codon[pos % 3 + 1:]
    old_aa, new_aa = CODE[old_codon], CODE[new_codon]
    if new_aa == "*":
        effect, reason = "deleterious", "stop gained"
    elif old_aa == new_aa:
        effect, reason = "benign", "synonymous"
    elif conserved[codon_index]:
        effect, reason = "deleterious", "amino acid change at a conserved codon"
    elif hidden[codon_index]:
        effect, reason = "deleterious", "amino acid change at a hidden functional site"
    else:
        effect, reason = "benign", "amino acid change at a variable codon"
    rows.append({"variant_id": f"v{len(rows) + 1:03d}", "position": pos + 1, "reference_base": focal[pos],
                 "alternative_base": new_base, "codon": codon_index + 1, "reference_aa": old_aa,
                 "alternative_aa": new_aa, "effect": effect, "reason": reason})

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "gene_family.fasta", "w", newline="\n") as fh:
    for name, seq in species.items():
        fh.write(f">{name}\n")
        for i in range(0, len(seq), 60):
            fh.write(seq[i:i + 60] + "\n")
with open(OUT / "variants.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
with open(OUT / "truth_codons.csv", "w", newline="") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["codon", "conserved_in_simulation", "hidden_functional_site"])
    w.writerows([[i + 1, int(conserved[i]), int(hidden[i])] for i in range(N_CODONS)])

n_del = sum(r["effect"] == "deleterious" for r in rows)
print(f"{len(species)} sequences of {len(focal)} bp, {len(rows)} variants, {n_del} deleterious")
print("focal protein starts:", translate(focal)[:40])

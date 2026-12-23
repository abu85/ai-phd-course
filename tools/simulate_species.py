"""Create the simulated species records in data/species/. Run: python tools/simulate_species.py

Planted patterns:
- recording effort grows about sixfold, with a jump in 2019 (a new reporting app)
- Bombus terrestris: raw records rise, share of records stays level
- Triturus cristatus: raw records rise, share of records falls by about half
- Betula pendula: share of records rises slightly
"""

import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "data" / "species"
YEARS = range(2010, 2026)
SPECIES = {  # name: (group, share in first year, share in last year)
    "Bombus terrestris": ("insect", 0.020, 0.020),
    "Triturus cristatus": ("amphibian", 0.120, 0.060),
    "Betula pendula": ("plant", 0.010, 0.013),
}
EFFORT = {"insect": 9000, "amphibian": 1500, "plant": 14000}
NAMES = [
    ("Bombus terrestris", "Bombus terrestris", "ACCEPTED"),
    ("Apis terrestris", "Bombus terrestris", "SYNONYM"),
    ("Triturus cristatus", "Triturus cristatus", "ACCEPTED"),
    ("Triton cristatus", "Triturus cristatus", "SYNONYM"),
    ("Betula pendula", "Betula pendula", "ACCEPTED"),
    ("Betula verrucosa", "Betula pendula", "SYNONYM"),
]

rng = np.random.default_rng(2027)
OUT.mkdir(parents=True, exist_ok=True)
totals, rows = {}, []
for group, start in EFFORT.items():
    for i, year in enumerate(YEARS):
        level = start * (1 + 0.08 * i) * (2.7 if year >= 2019 else 1)
        totals[group, year] = int(rng.poisson(level))
        rows.append([f"ALL {group}", group, year, totals[group, year]])
for name, (group, first, last) in SPECIES.items():
    for i, year in enumerate(YEARS):
        share = first + (last - first) * i / (len(YEARS) - 1)
        rows.append([name, group, year, int(rng.binomial(totals[group, year], share))])

with open(OUT / "records_per_year.csv", "w", newline="") as fh:
    csv.writer(fh, lineterminator="\n").writerows([["scientific_name", "group", "year", "records"], *rows])
with open(OUT / "names.csv", "w", newline="") as fh:
    csv.writer(fh, lineterminator="\n").writerows([["name", "accepted_name", "status"], *NAMES])
print("Wrote", OUT)

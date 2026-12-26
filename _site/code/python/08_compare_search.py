"""
Session 8, exercise 8.5: does searching by meaning beat searching by words?

    python code/python/08_compare_search.py
    python code/python/08_compare_search.py --components 4 --cut-off 0.4

Both methods are run on the same 17 questions. A question counts as answered
when the expected paragraph is among the passages that pass the cut-off, and an
unanswerable question counts as answered when no passage passes it.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from phd_tools import DATA_DIR, meaning, retrieval  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--components", type=int, default=meaning.COMPONENTS)
ap.add_argument("--cut-off", type=float, default=retrieval.MIN_SCORE)
args = ap.parse_args()

questions = list(csv.DictReader(open(DATA_DIR / "docs" / "questions.csv", encoding="utf-8")))
by_words = retrieval.INDEX
by_meaning = meaning.MeaningIndex(args.components)

counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))
for q in questions:
    for name, index in (("words", by_words), ("meaning", by_meaning)):
        found = [p.source for p, score in index.search(q["question"], 3) if score >= args.cut_off]
        right = q["expected_source"] in found if q["expected_source"] else not found
        counts[name][q["type"]][0] += right
        counts[name][q["type"]][1] += 1

print(f"cut-off {args.cut_off}, {args.components} components\n")
print(f"{'question type':<16}{'by words':>10}{'by meaning':>12}")
for kind in ("direct", "paraphrase", "unanswerable"):
    w, m = counts["words"][kind], counts["meaning"][kind]
    print(f"{kind:<16}{f'{w[0]}/{w[1]}':>10}{f'{m[0]}/{m[1]}':>12}")

print("\nWhere the two disagree:")
for q in questions:
    words = retrieval.INDEX.search(q["question"], 1)[0]
    sense = by_meaning.search(q["question"], 1)[0]
    if words[0].source != sense[0].source:
        print(f"  {q['id']} {q['question'][:52]:<54} words {words[0].source} ({words[1]:.2f})"
              f"   meaning {sense[0].source} ({sense[1]:.2f})   expected {q['expected_source'] or 'nothing'}")

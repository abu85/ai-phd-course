"""
Session 10: test the document agent on questions with known answers.

    python code/python/10_evaluate.py --backend mock
    python code/python/10_evaluate.py --backend ollama --repeats 3

Three things are checked for every question:
    retrieved  the right paragraph was among the passages the agent received
    correct    the answer contains the expected value, or says that the documents do not answer
    cited      every source label in the answer was really retrieved
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from phd_tools import DATA_DIR, OUTPUT_DIR, Agent, make_backend, retrieval  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--backend", default="mock")
ap.add_argument("--model", default=None)
ap.add_argument("--repeats", type=int, default=1)
ap.add_argument("--questions", default=str(DATA_DIR / "docs" / "questions.csv"))
args = ap.parse_args()

rows = []
for q in csv.DictReader(open(args.questions, encoding="utf-8")):
    for repeat in range(1, args.repeats + 1):
        backend = make_backend(args.backend, args.model, mock_plan=[("search_documents", {"query": q["question"]})],
                               mock_final=retrieval.quote_best_passage)
        agent = Agent(retrieval.TOOLS, retrieval.SYSTEM_PROMPT, backend=backend, verbose=False)
        answer = agent.run(q["question"])
        received = " ".join(e["content"] for e in agent.trace if e["kind"] == "tool_result")
        citations = retrieval.citation_report(agent)
        retrieved = f'"{q["expected_source"]}"' in received if q["expected_source"] else None
        rows.append({"id": q["id"], "type": q["type"], "repeat": repeat, "retrieved": retrieved,
                     "correct": bool(re.search(q["answer_regex"], answer, re.I)),
                     "cited": not citations["never_retrieved"], "answer": answer})
        r = rows[-1]
        print(f"{'ok  ' if r['correct'] else 'MISS'} {q['id']} {q['type']:<13} {answer[:80]}")

out = OUTPUT_DIR / f"evaluation_{args.backend}.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"\n{'type':<14}{'correct':>9}{'retrieved':>11}")
by_type = defaultdict(list)
for r in rows:
    by_type[r["type"]].append(r)
for name, group in by_type.items():
    found = [r["retrieved"] for r in group if r["retrieved"] is not None]
    share = f"{sum(found)}/{len(found)}" if found else "-"
    print(f"{name:<14}{sum(r['correct'] for r in group):>6}/{len(group)}{share:>11}")
print("Saved", out)

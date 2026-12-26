"""
Session 7: ask questions about a folder of documents, with sources.

    python code/python/07_ask_documents.py --backend mock
    python code/python/07_ask_documents.py --backend ollama -q "Why did the blight forecast miss outbreaks?"

With --backend mock no language model is used: the script quotes the best passage.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from phd_tools import Agent, make_backend, retrieval  # noqa: E402

QUESTION = "Which cover crop took up the most nitrogen before winter?"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("-q", "--question", default=QUESTION)
ap.add_argument("--backend", default="mock", help="mock | ollama | anthropic | openai")
ap.add_argument("--model", default=None)
args = ap.parse_args()

print("Passages found:")
for passage, score in retrieval.INDEX.search(args.question, k=3):
    note = "" if score >= retrieval.MIN_SCORE else "  (below the cut-off)"
    print(f"  {score:.3f}  {passage.source}  {passage.title}{note}")

backend = make_backend(args.backend, args.model, mock_plan=[("search_documents", {"query": args.question})],
                       mock_final=retrieval.quote_best_passage)
agent = Agent(retrieval.TOOLS, retrieval.SYSTEM_PROMPT, backend=backend, verbose=False)
print("\nAnswer:\n" + agent.run(args.question))
print("\nCitation check:", retrieval.citation_report(agent))

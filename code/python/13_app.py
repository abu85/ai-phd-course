"""
Workshop: the document agent as a small web app.

    streamlit run code/python/13_app.py

Without a language model the app quotes the best passage. To use a local model:
    APP_BACKEND=ollama streamlit run code/python/13_app.py
"""

import csv
import os
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from phd_tools import OUTPUT_DIR, Agent, make_backend, retrieval  # noqa: E402

BACKEND = os.getenv("APP_BACKEND", "mock")
LOG = OUTPUT_DIR / "app_feedback.csv"


def ask(question: str) -> dict:
    """All the logic is here, so it can be tested without the web page."""
    backend = make_backend(BACKEND, mock_plan=[("search_documents", {"query": question})],
                           mock_final=retrieval.quote_best_passage)
    agent = Agent(retrieval.TOOLS, retrieval.SYSTEM_PROMPT, backend=backend, verbose=False)
    answer = agent.run(question)
    return {"question": question, "answer": answer, "check": retrieval.citation_report(agent),
            "passages": [(p, s) for p, s in retrieval.INDEX.search(question, 3) if s >= retrieval.MIN_SCORE]}


def save_feedback(result: dict, verdict: str) -> None:
    is_new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if is_new:
            w.writerow(["time", "backend", "question", "answer", "verdict"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), BACKEND, result["question"], result["answer"], verdict])


st.title("Ask the field reports")
st.write("Answers come from 12 simulated research reports. Check the passages before you use an answer.")
if BACKEND == "mock":
    st.info("No language model is connected. The app quotes the best matching passage.")

with st.form("ask"):
    question = st.text_input("Your question", placeholder="How many sprays did the forecast fields receive?")
    submitted = st.form_submit_button("Ask")
if submitted and question.strip():
    try:
        st.session_state["result"] = ask(question.strip())
    except Exception as error:
        st.session_state.pop("result", None)
        st.error(f"The language model did not answer. Is it running? ({type(error).__name__})")

result = st.session_state.get("result")
if result:
    st.subheader("Answer")
    st.write(result["answer"])
    if result["check"]["never_retrieved"]:
        st.error("The answer names a source that was not found: " + ", ".join(result["check"]["never_retrieved"]))
    elif result["passages"] and not result["check"]["has_citation"]:
        st.warning("The answer has no source label. Read the passages below.")
    st.subheader("Passages")
    if not result["passages"]:
        st.write("No passage matched your question well enough.")
    for passage, score in result["passages"]:
        with st.expander(f"{passage.source} · {passage.title} · score {score:.2f}"):
            st.write(passage.text)
    st.write("Was this answer correct?")
    left, right = st.columns(2)
    if left.button("Yes, correct"):
        save_feedback(result, "correct")
        st.success("Saved.")
    if right.button("No, wrong"):
        save_feedback(result, "wrong")
        st.success("Saved.")

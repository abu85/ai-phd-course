"""Shared command-line options for the module scripts."""

from __future__ import annotations

import argparse

from .core import Agent, make_backend


def run_cli(description: str, tools, system: str, default_question: str, mock_plan, max_steps: int = 12):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("-q", "--question", default=default_question, help="question for the agent")
    ap.add_argument("--backend", default=None, help="anthropic | openai | ollama | mock (default: auto)")
    ap.add_argument("--model", default=None, help="model name, e.g. claude-sonnet-5-5 or qwen3:8b")
    ap.add_argument("--trace", default=None, help="save the full agent trace to this JSON file")
    ap.add_argument("--quiet", action="store_true", help="only print the final answer")
    args = ap.parse_args()

    backend = make_backend(args.backend, args.model, mock_plan=mock_plan)
    if type(backend).__name__ == "MockBackend" and args.question != default_question:
        print("NOTE: the mock backend follows a fixed script and ignores your question.\n")
    agent = Agent(tools, system=system, backend=backend, max_steps=max_steps, verbose=not args.quiet)
    answer = agent.run(args.question)
    print("\n" + "=" * 70 + "\nFINAL ANSWER\n" + "=" * 70 + "\n" + answer)
    if args.trace:
        agent.save_trace(args.trace)
        print(f"\nTrace saved to {args.trace}")
    return agent

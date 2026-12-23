"""Helpers for checking agent answers (Module 9)."""

from __future__ import annotations

import re


def _numbers(text: str) -> set[str]:
    """Numbers in a text, normalised (e.g. '0.0450' -> '0.045', '1,150' -> '1150')."""
    out = set()
    for n in re.findall(r"(?<![\w.])-?\d[\d,]*\.?\d*(?:e-?\d+)?", text):
        n = n.replace(",", "").rstrip(".")
        try:
            v = float(n)
        except ValueError:
            continue
        out.add(f"{v:.6g}")
    return out


def grounding_report(agent, ignore_below: float = 10, extra_allowed: set[str] | None = None) -> dict:
    """Which numbers in the final answer never appeared in the question or any tool result?

    A cheap hallucination detector: every statistic the agent reports should be traceable
    to a tool output. Small integers (< ignore_below) are ignored because they are usually
    counts, list positions or chromosome numbers. Rounded values ('0.05' for '0.0458') will be
    flagged, which is a useful prompt to check them by hand.
    """
    answer = next((e["text"] for e in reversed(agent.trace) if e["kind"] == "answer"), "")
    sources = " ".join(e.get("content", "") or e.get("text", "") for e in agent.trace if e["kind"] in ("tool_result", "user"))
    allowed = _numbers(sources) | (extra_allowed or set())
    reported = {n for n in _numbers(answer) if abs(float(n)) >= ignore_below or "." in n}
    ungrounded = sorted(reported - allowed, key=float)
    return {"numbers_reported": len(reported), "ungrounded": ungrounded, "grounded_fraction": round(1 - len(ungrounded) / max(len(reported), 1), 2)}


def tool_calls(agent) -> list[str]:
    return [e["name"] for e in agent.trace if e["kind"] == "tool_call"]


def token_usage(agent) -> dict:
    u = [e for e in agent.trace if e["kind"] == "usage"]
    return {"input_tokens": sum(e.get("input_tokens", 0) for e in u), "output_tokens": sum(e.get("output_tokens", 0) for e in u)}

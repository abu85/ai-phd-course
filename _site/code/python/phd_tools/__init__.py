"""Teaching package for the PhD course on LLMs, agents and small deployments.

core.py, cli.py and evaluation.py come unchanged from the workshop
'Agentic AI for Agriculture and Biology' (github.com/abu85/agentic-ai-agribio, MIT).
retrieval.py and species.py are new in this course.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.getenv("COURSE_DATA", ROOT / "data"))
OUTPUT_DIR = Path(os.getenv("COURSE_OUTPUT", ROOT / "outputs"))
OUTPUT_DIR.mkdir(exist_ok=True)

from .core import Agent, MockBackend, Tool, ToolCall, make_backend, tool  # noqa: E402

__all__ = ["Agent", "MockBackend", "Tool", "ToolCall", "make_backend", "tool", "DATA_DIR", "OUTPUT_DIR", "ROOT"]

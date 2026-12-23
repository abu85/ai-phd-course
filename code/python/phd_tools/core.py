"""
agribio_agents.core: a small, readable agent framework for teaching.

An *agent* is an LLM placed in a loop:

    1. send the conversation + a list of tools to the model
    2. if the model asks for tool calls -> run them, append the results, go to 1
    3. if the model answers in plain text -> stop and return the answer

That is the whole idea. Everything else here is plumbing to make that loop work
with several providers:

    backend="anthropic"  Claude models via the Anthropic API (ANTHROPIC_API_KEY)
    backend="openai"     OpenAI or any OpenAI-compatible server (OPENAI_API_KEY)
    backend="ollama"     local open-weight models via Ollama (free, no key)
    backend="mock"       a scripted stand-in: no network, no key; for learning
                         the mechanics and for running the course offline

The code is deliberately short (about 300 lines) so participants can read all of it.
Production frameworks (Claude Agent SDK, LangGraph, Pydantic AI, smolagents, ellmer
in R) do the same thing with more features.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, get_type_hints

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema for the arguments
    func: Callable[..., Any]
    requires_approval: bool = False

    def __call__(self, *args, **kwargs):  # a Tool can still be called like the original function
        return self.func(*args, **kwargs)


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (summary, {arg: description})."""
    doc = inspect.cleandoc(doc or "")
    parts = re.split(r"\n\s*Args:\s*\n", doc, maxsplit=1)
    summary = parts[0].strip()
    arg_docs: dict[str, str] = {}
    if len(parts) == 2:
        current = None
        for line in parts[1].splitlines():
            m = re.match(r"\s*(\w+)\s*(\([^)]*\))?\s*:\s*(.*)", line)
            if m and not line.startswith(" " * 8):
                current = m.group(1)
                arg_docs[current] = m.group(3).strip()
            elif current and line.strip():
                arg_docs[current] += " " + line.strip()
    return summary, arg_docs


def tool(func: Callable | None = None, *, requires_approval: bool = False):
    """Decorator that turns a normal Python function into a Tool.

    The JSON schema the model sees is built from the type hints and the
    Google-style docstring. Good descriptions matter: they are the *only* thing
    the model knows about your function.
    """

    def wrap(f: Callable) -> Tool:
        hints = get_type_hints(f)
        summary, arg_docs = _parse_docstring(f.__doc__)
        props, required = {}, []
        for name, p in inspect.signature(f).parameters.items():
            t = hints.get(name, str)
            if type(None) in getattr(t, "__args__", ()):  # Optional[X] / X | None -> X
                t = next(a for a in t.__args__ if a is not type(None))
            origin = getattr(t, "__origin__", None)
            schema: dict[str, Any] = {"type": _PY_TO_JSON.get(origin or t, "string")}
            if schema["type"] == "array":
                schema["items"] = {"type": "string"}
            if name in arg_docs:
                schema["description"] = arg_docs[name]
            if p.default is inspect.Parameter.empty:
                required.append(name)
            else:
                schema["description"] = schema.get("description", "") + f" (default: {p.default!r})"
            props[name] = schema
        params = {"type": "object", "properties": props, "required": required}
        return Tool(f.__name__, summary, params, f, requires_approval)

    return wrap(func) if func is not None else wrap


# ---------------------------------------------------------------------------
# Provider-neutral messages
# ---------------------------------------------------------------------------
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)


# messages are plain dicts:
#   {"role": "user", "content": str}
#   {"role": "assistant", "content": str, "tool_calls": [ToolCall, ...]}
#   {"role": "tool", "tool_call_id": str, "name": str, "content": str}


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class AnthropicBackend:
    def __init__(self, model: str | None = None, max_tokens: int = 2048):
        import anthropic  # imported lazily so the mock backend needs no extra packages

        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("AGENT_MODEL", "claude-haiku-5-5")
        self.max_tokens = max_tokens

    def complete(self, system: str, messages: list[dict], tools: list[Tool]) -> Reply:
        api_msgs: list[dict] = []
        for m in messages:
            if m["role"] == "user":
                api_msgs.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks: list[dict] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls", []):
                    blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments})
                if not blocks:  # the API rejects empty assistant turns
                    blocks.append({"type": "text", "text": "(no text)"})
                api_msgs.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                # consecutive tool results go into ONE user message
                if api_msgs and api_msgs[-1]["role"] == "user" and isinstance(api_msgs[-1]["content"], list):
                    api_msgs[-1]["content"].append(block)
                else:
                    api_msgs.append({"role": "user", "content": [block]})
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=system, messages=api_msgs)
        if tools:
            kwargs["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]
        resp = self.client.messages.create(**kwargs)
        reply = Reply(usage={"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens})
        for block in resp.content:
            if block.type == "text":
                reply.text += block.text
            elif block.type == "tool_use":
                reply.tool_calls.append(ToolCall(block.id, block.name, dict(block.input)))
        return reply


class OpenAICompatBackend:
    """OpenAI's Chat Completions API, which many servers (Ollama, vLLM, LM Studio) also speak."""

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key or os.getenv("OPENAI_API_KEY", "not-needed"))
        self.model = model or os.getenv("AGENT_MODEL", "gpt-4.1-mini")

    def complete(self, system: str, messages: list[dict], tools: list[Tool]) -> Reply:
        api_msgs: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [
                        {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                        for tc in m["tool_calls"]
                    ]
                api_msgs.append(msg)
            elif m["role"] == "tool":
                api_msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                api_msgs.append({"role": "user", "content": m["content"]})
        kwargs: dict[str, Any] = dict(model=self.model, messages=api_msgs)
        if tools:
            kwargs["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in tools
            ]
        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0].message
        reply = Reply(text=choice.content or "")
        if resp.usage:
            reply.usage = {"input_tokens": resp.usage.prompt_tokens, "output_tokens": resp.usage.completion_tokens}
        for tc in choice.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            reply.tool_calls.append(ToolCall(tc.id, tc.function.name, args))
        return reply


class MockBackend:
    """A scripted 'model' for offline teaching.

    It does NOT understand your question. It simply requests the tool calls in
    `plan`, one per turn, and then writes a final answer that pastes the tool
    results together. That is enough to watch the agent loop work, and to test
    your tools, without any API key.

    plan:   list of (tool_name, arguments) pairs
    final:  optional function(messages) -> str for the final answer
    """

    def __init__(self, plan: list[tuple[str, dict]] | None = None, final: Callable[[list[dict]], str] | None = None):
        self.plan = plan or []
        self.final = final
        self.model = "mock"

    def complete(self, system: str, messages: list[dict], tools: list[Tool]) -> Reply:
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        n_done = sum(1 for m in messages[last_user:] if m["role"] == "tool")
        if n_done < len(self.plan):
            name, args = self.plan[n_done]
            return Reply(text=f"(mock) I will call `{name}`.", tool_calls=[ToolCall(f"mock_{n_done}", name, args)])
        if self.final:
            return Reply(text=self.final(messages))
        results = [m["content"] for m in messages[last_user:] if m["role"] == "tool"]
        body = "\n\n".join(f"Result {i + 1}:\n{r}" for i, r in enumerate(results)) or "No tools were called."
        return Reply(text="[MOCK ANSWER - a real model would interpret these results]\n\n" + body)


def make_backend(name: str | None = None, model: str | None = None, mock_plan=None, mock_final=None):
    """Pick a backend. Order of preference if `name` is None:
    AGENT_BACKEND env var -> anthropic (if key set) -> openai (if key set) -> mock."""
    name = (name or os.getenv("AGENT_BACKEND") or "").lower()
    if not name:
        name = "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "openai" if os.getenv("OPENAI_API_KEY") else "mock"
    if name == "anthropic":
        return AnthropicBackend(model)
    if name == "openai":
        return OpenAICompatBackend(model, base_url=os.getenv("OPENAI_BASE_URL"))
    if name == "ollama":
        url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return OpenAICompatBackend(model or os.getenv("AGENT_MODEL", "qwen3:8b"), base_url=url, api_key="ollama")
    if name == "mock":
        return MockBackend(mock_plan, mock_final)
    raise ValueError(f"Unknown backend '{name}'. Use anthropic, openai, ollama or mock.")


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------
def _ask_human(call: ToolCall) -> bool:
    print(f"\n⚠️  The agent wants to run `{call.name}` with arguments:\n{json.dumps(call.arguments, indent=2)}")
    return input("Allow? [y/N] ").strip().lower() in {"y", "yes"}


class Agent:
    def __init__(
        self,
        tools: list[Tool],
        system: str = "You are a careful scientific assistant.",
        backend=None,
        max_steps: int = 10,
        verbose: bool = True,
        approve: Callable[[ToolCall], bool] = _ask_human,
    ):
        self.tools = {t.name: t for t in tools}
        self.system = system
        self.backend = backend or make_backend()
        self.max_steps = max_steps
        self.verbose = verbose
        self.approve = approve
        self.messages: list[dict] = []
        self.trace: list[dict] = []  # everything that happened, for logging and evaluation

    def _log(self, kind: str, **data):
        self.trace.append({"t": round(time.time(), 3), "kind": kind, **data})
        if self.verbose:
            if kind == "tool_call":
                print(f"  🔧 {data['name']}({json.dumps(data['arguments'])})")
            elif kind == "tool_result":
                preview = data["content"][:300].replace("\n", " ")
                print(f"     ↳ {preview}{'…' if len(data['content']) > 300 else ''}")
            elif kind == "thought" and data["text"].strip():
                print(f"  💭 {data['text'].strip()[:300]}")

    def _run_tool(self, call: ToolCall) -> str:
        t = self.tools.get(call.name)
        if t is None:
            return f"ERROR: unknown tool '{call.name}'. Available: {', '.join(self.tools)}"
        if t.requires_approval and not self.approve(call):
            return "The human reviewer declined this action. Choose another approach or explain what you would do."
        try:
            result = t(**call.arguments)
        except Exception as e:  # errors go back to the model so it can recover
            return f"ERROR while running {call.name}: {type(e).__name__}: {e}"
        return result if isinstance(result, str) else json.dumps(result, indent=2, default=str)

    def run(self, question: str) -> str:
        """Ask a question; keep calling tools until the model gives a final answer."""
        if self.verbose:
            print(f"\n🧑 {question}\n🤖 backend={type(self.backend).__name__} model={self.backend.model}")
        self.messages.append({"role": "user", "content": question})
        self._log("user", text=question)
        for step in range(self.max_steps):
            reply = self.backend.complete(self.system, self.messages, list(self.tools.values()))
            self._log("usage", step=step, **reply.usage)
            self.messages.append({"role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls})
            if not reply.tool_calls:
                self._log("answer", text=reply.text)
                return reply.text
            self._log("thought", text=reply.text)
            for call in reply.tool_calls:
                self._log("tool_call", name=call.name, arguments=call.arguments)
                result = self._run_tool(call)
                self._log("tool_result", name=call.name, content=result)
                self.messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": result})
        msg = f"Stopped after {self.max_steps} steps without a final answer."
        self._log("answer", text=msg)
        return msg

    def save_trace(self, path: str) -> None:
        """Write the full trace as JSON (good practice for reproducibility)."""
        with open(path, "w") as fh:
            json.dump({"system": self.system, "model": self.backend.model, "trace": self.trace}, fh, indent=2, default=str)

"""Model backends: the Claude API, and a scripted stand-in for tests and offline runs.

Both expose ``create(system, tools, messages)`` and return an object with
``content`` (blocks with ``type``, and ``text`` / ``id`` / ``name`` / ``input``),
``stop_reason``, ``usage`` and ``model``, which is the shape of an Anthropic
SDK ``Message``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

DEFAULT_MODEL = "claude-opus-5-5"

# USD per million tokens: input, output, cache write (5-minute TTL), cache read.
# List prices on the Claude API as of November 2026; used only for the cost estimate in reports.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
}


class BackendError(RuntimeError):
    pass


class AnthropicBackend:
    """Calls the Messages API.

    Claude Opus 5.5 always uses adaptive thinking, so only the effort level is
    set. Automatic prompt caching is on, so each turn of the loop reads the
    conversation so far from cache instead of paying for it again. Server-side
    fallbacks are requested so that a safety-classifier decline is retried on
    a fallback model inside the same call.
    """

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "high", max_tokens: int = 16000,
                 fallbacks: bool = True, client=None):
        import anthropic
        self.model, self.effort, self.max_tokens, self.fallbacks = model, effort, max_tokens, fallbacks
        self.client = client or anthropic.Anthropic()  # credentials from `ant auth login` or ANTHROPIC_API_KEY

    def create(self, system: str, tools: list[dict], messages: list[dict]):
        import anthropic
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=system, tools=tools,
                      messages=messages, output_config={"effort": self.effort},
                      cache_control={"type": "ephemeral"})
        try:
            if self.fallbacks:
                # `fallbacks` is newer than some SDK releases, so it is sent as an extra body field.
                return self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                        extra_body={"fallbacks": "default"}, **kwargs)
            return self.client.messages.create(**kwargs)
        except anthropic.AuthenticationError as e:
            raise BackendError("authentication failed: run `ant auth login` or set ANTHROPIC_API_KEY") from e
        except anthropic.BadRequestError as e:
            raise BackendError(f"bad request: {e.message}") from e
        except anthropic.RateLimitError as e:
            raise BackendError("rate limited after the SDK's retries; try again later") from e
        except anthropic.APIStatusError as e:
            raise BackendError(f"API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise BackendError("could not reach the API") from e


# ----------------------------------------------------------------------------- scripted backend

@dataclass
class Block:
    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict | None = None


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


@dataclass
class Reply:
    content: list[Block]
    stop_reason: str
    usage: Usage = field(default_factory=Usage)
    model: str = "scripted"
    stop_details: dict | None = None


_ids = itertools.count(1)


def text(s: str) -> Block:
    return Block("text", text=s)


def call(name: str, **inputs) -> Block:
    return Block("tool_use", id=f"toolu_scripted_{next(_ids):04d}", name=name, input=inputs)


Turn = list[Block] | Reply | Callable[[list[dict]], "list[Block] | Reply"]


class ScriptedBackend:
    """Plays back a fixed sequence of model turns.

    Each turn is a list of blocks, a complete ``Reply`` (to simulate stop
    reasons such as ``refusal``), or a function of the conversation so far,
    which lets a script react to tool output. Used by the tests and by the
    oracle run of the evaluation, which checks the harness without a model.
    """

    model = "scripted"

    def __init__(self, turns: list[Turn]):
        self.turns = list(turns)
        self.requests: list[list[dict]] = []

    def create(self, system: str, tools: list[dict], messages: list[dict]) -> Reply:
        self.requests.append(list(messages))
        if not self.turns:
            return Reply([text("(script exhausted)")], "end_turn")
        turn = self.turns.pop(0)
        if callable(turn):
            turn = turn(messages)
        if isinstance(turn, Reply):
            return turn
        stop = "tool_use" if any(b.type == "tool_use" for b in turn) else "end_turn"
        return Reply(turn, stop)


def last_tool_output(messages: list[dict]) -> str:
    """Text of the most recent tool result in a conversation (for reactive scripts)."""
    for m in reversed(messages):
        if m["role"] == "user" and isinstance(m["content"], list):
            for b in reversed(m["content"]):
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    return b["content"]
    raise ValueError("no tool result in the conversation")

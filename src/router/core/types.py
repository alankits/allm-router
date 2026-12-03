"""Core types shared by every layer: the one internal request type, decisions, responses.

The canonical request is the single internal shape both API formats normalise into
(PLAN section 5). Everything downstream knows this type only — never the wire format.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

ApiFormat = Literal["openai", "anthropic"]


@dataclass
class Block:
    """One content block inside a message.

    Canonical block types: "text", "tool_use", "tool_result". Provider-specific
    parts the canonical layer does not model (e.g. OpenAI image parts) are kept
    with type ``raw`` and their original dict in ``raw``, so round trips do not
    silently drop or reshape anything.
    """

    type: str  # noqa: A003 - block kind, not the python builtin
    text: str | None = None
    id: str | None = None  # tool_use block id
    name: str | None = None
    input: dict[str, Any] | None = None  # tool_use arguments as an object
    tool_use_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # provider-specific keys
    raw: dict[str, Any] | None = None


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str | list[Block] | None = None
    name: str | None = None
    tool_call_id: str | None = None  # OpenAI role:"tool" messages


@dataclass
class CanonicalRequest:
    messages: list[Message]
    tools: list[dict[str, Any]] | None  # canonical: {name, description, input_schema}
    stream: bool
    max_tokens: int | None
    session_id: str | None  # from a client header if present, else a hash
    api_format: ApiFormat
    requested_model: str  # what the agent asked for, often an alias like "auto"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Decision:
    model: str
    tier: str  # tier name from config, e.g. "local-small"
    source: str  # privacy | sticky | rules | ranker | bandit | fallback
    reason: str  # one plain sentence a user can read
    confidence: float | None = None
    features: dict[str, Any] = field(default_factory=dict)  # snapshot used to decide


@dataclass
class AdapterResponse:
    status_code: int
    data: dict[str, Any]  # the provider's JSON response, passthrough-ready
    usage: dict[str, Any] | None = None  # {prompt_tokens, completion_tokens} if present


@dataclass
class Chunk:
    """One server-sent-event payload from a streaming completion.

    ``data`` is the parsed JSON payload (None for the SSE terminator). ``line``
    carries the provider's original data line when known, for byte-faithful
    passthrough of the stream framing.
    """

    data: dict[str, Any] | None
    line: str | None = None


@dataclass
class Context:
    """Everything a policy may need beyond the request itself."""

    current_sticky_model: str | None = None
    config: Any = None  # RouterConfig; typed lazily to avoid an import cycle
    session_id: str | None = None
    is_private_session: bool = False
    step_index: int = 0
    requests_since_switch: int = 0


class Policy(Protocol):
    """A policy returns None to pass the request to the next policy in the chain."""

    def decide(self, req: CanonicalRequest, feats: dict[str, Any], ctx: Context) -> Decision | None: ...


class Adapter(Protocol):
    """A provider-call layer: hidden behind this, HTTP details change in one file."""

    async def complete(self, model: str, req: CanonicalRequest) -> AdapterResponse: ...

    def stream(self, model: str, req: CanonicalRequest) -> AsyncIterator[Chunk]: ...

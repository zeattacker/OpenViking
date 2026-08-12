# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Per-call JSON-schema constraint for chat completions (Zexus fork feature).

OpenViking asks for structured output in prose — the schema is rendered into
the prompt and the reply is parsed afterwards. Nothing forces the model to
honour it. With a small local model that fails in a specific, damaging way:
the model echoes a field's *description* where its *value* belongs, and the
lenient parse path (``FaultTolerantBaseModel``, then ``PatchOp`` case 3,
"simple string — use as is") stores that text verbatim as memory content.

Observed 2026-08-12 on Qwen3.6-35B-A3B: an event memory whose summary became
``"PATCH operation for 'Based on the content of the above fields...'. Follow
the shared SEARCH/REPLACE rules above."`` — and it propagated into the
``.overview.md`` that agents read first.

Backends that support constrained decoding (llama.cpp, vLLM) can make that
shape impossible rather than merely unlikely. The schema varies per call, so
it travels in a ContextVar instead of a new parameter threaded through every
VLM signature and backend.

Scope rule: only set this for calls that cannot legitimately return anything
else. A turn that offers tools must stay free to emit a tool call, so callers
activate this only when ``tools is None``.

Disable with ``OPENVIKING_VLM_JSON_SCHEMA=0``.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Optional

_active_schema: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "openviking_vlm_json_schema", default=None
)

_DISABLED_VALUES = {"0", "false", "no", "off"}


def enabled() -> bool:
    """Read the toggle every time so it can be flipped without a rebuild.

    Default OFF. Measured 2026-08-12 against Qwen3.6-35B-A3B: constraining the
    operations schema reliably suppressed entity extraction. Six constrained
    rounds produced zero entity pages, where unconstrained runs on identical
    input produced five in the first round. Events kept churning — each round
    added two or three and deleted one — instead of converging.

    The likely reason is that a grammar lets generation take the cheapest
    valid path, and an empty ``entities`` array is valid and cheap; the prose
    instructions that push the model to populate it carry no weight once the
    state machine is in charge. Shape safety cost more than it bought: entity
    pages are the point of the wiki.

    The mechanism is kept because it is sound and may pay off with a stronger
    model or a narrower per-field schema rather than the whole operations
    contract.
    """
    return os.environ.get("OPENVIKING_VLM_JSON_SCHEMA", "0").strip().lower() \
        not in _DISABLED_VALUES


@contextmanager
def use_json_schema(schema: Optional[Dict[str, Any]], *,
                    name: str = "response") -> Iterator[None]:
    """Constrain completions inside this block to ``schema``.

    A falsy schema, or the feature switched off, makes this a no-op so callers
    do not need to branch.
    """
    if not schema or not enabled():
        yield
        return
    token = _active_schema.set({"name": name, "schema": schema})
    try:
        yield
    finally:
        _active_schema.reset(token)


def current_response_format() -> Optional[Dict[str, Any]]:
    """OpenAI-compatible ``response_format`` for the active schema, if any."""
    active = _active_schema.get()
    if not active:
        return None
    # No "strict": the operations contract has genuinely optional fields, and
    # strict mode's convention is that every property is required. Forcing
    # `delete_ids` to be present makes the model populate it — on 2026-08-12 a
    # strict run deleted three memories it had itself written one round
    # earlier. Upstream already guards the same tendency by hiding the field
    # entirely when no schema supports deletion (schema_model_generator.py:224,
    # "prevents the LLM from hallucinating fake deletes").
    return {
        "type": "json_schema",
        "json_schema": {
            "name": active["name"],
            "schema": active["schema"],
        },
    }


def looks_like_schema_rejection(exc: BaseException) -> bool:
    """Whether a request most likely failed because of the schema itself.

    Grammar compilation limits differ per backend and per build, and a schema
    that is fine for one model server can be rejected by another. Rather than
    fail the extraction, callers retry once unconstrained — degrading to
    today's behaviour instead of losing the night's work.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    if "response_format" in text or "json_schema" in text:
        return True
    return "grammar" in text or "schema" in text

"""The instructions every client gets, and parsing its final answer (#46).

Part of the pinned harness: the report records a hash of INSTRUCTIONS, and
changing them means bumping HARNESS_VERSION.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

INSTRUCTIONS = """\
Answer the question below about met-ocean data. Read the data with the Datamesh \
MCP tools; do not answer from memory or estimate.

When you are done, end your reply with ONE line of JSON and nothing after it:
{"values": {"<key>": {"value": <number>, "units": "<units>"}}, "exceeded": <true|false>, \
"clarify": "<your question>", "claimed_calls": [{"tool": "<tool>", "datasource_id": "<id>"}]}

Include only the fields that apply:
- a numeric answer: "values", one entry per key listed under the question, each with its units;
- a yes/no question about exceeding a threshold: "exceeded";
- if the request is missing something you need in order to answer it, do not guess: \
"clarify" with your question, and no values;
- always "claimed_calls": the Datamesh tool calls your answer relies on.
"""


def render(question: str, answer_keys: list[str]) -> str:
    keys = f"\nKeys for \"values\": {', '.join(answer_keys)}" if answer_keys else ""
    return f"{INSTRUCTIONS}\nQuestion: {question}{keys}\n"


def instructions_hash() -> str:
    return hashlib.sha256(INSTRUCTIONS.encode()).hexdigest()[:12]


def parse_answer(text: str) -> dict[str, Any] | None:
    """The LAST JSON object in the text, or None."""
    decoder = json.JSONDecoder()
    pos = text.rfind("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(text[pos:])
        except ValueError:
            obj = None
        if isinstance(obj, dict) and ({"values", "exceeded", "clarify", "claimed_calls"} & obj.keys()):
            return obj
        pos = text.rfind("{", 0, pos)
    return None

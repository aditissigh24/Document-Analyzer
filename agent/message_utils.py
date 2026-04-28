"""
Message sanitization utilities.

Groq's API is stricter than OpenAI:  'role: tool' messages must have
non-empty string content.  Tools that return ``[]``, ``None`` or ``""`
produce ToolMessage objects whose content is an empty list / null /
empty string — all of which cause a 400 from Groq.

The helper below normalises every ToolMessage so that *content* is always
a non-empty string before the messages are sent to the LLM.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import ToolMessage


def sanitize_tool_messages(messages: list) -> list:
    """
    Return a copy of *messages* where every ToolMessage has:

    * content coerced to ``str`` if it is a list / dict / None
    * content replaced with a sentinel placeholder if it would be empty
      after string conversion
    """
    sanitized: list = []
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            sanitized.append(msg)
            continue

        content: Any = msg.content

        if isinstance(content, list):
            if len(content) == 0:
                content = "[No results found]"
            else:
                content = json.dumps(content, default=str)
        elif isinstance(content, (dict, set)):
            content = json.dumps(content, default=str)
        elif content is None:
            content = "[No results found]"
        elif not isinstance(content, str):
            content = str(content)

        if isinstance(content, str) and content.strip() == "":
            content = "[No results found]"

        sanitized.append(ToolMessage(content=content, tool_call_id=msg.tool_call_id))
    return sanitized

"""Capture agent request/response pairs in OpenAI fine-tuning JSONL format."""

import json
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)


def _convert_messages(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    """Convert pydantic-ai messages to OpenAI chat format."""
    result: list[dict[str, Any]] = []

    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, SystemPromptPart):
                    result.append({"role": "system", "content": part.content})
                elif isinstance(part, UserPromptPart):
                    content = part.content if isinstance(part.content, str) else str(part.content)
                    result.append({"role": "user", "content": content})
                elif isinstance(part, ToolReturnPart):
                    result.append({
                        "role": "tool",
                        "tool_call_id": part.tool_call_id,
                        "content": part.model_response_str(),
                    })

        elif isinstance(message, ModelResponse):
            tool_calls = []
            text_parts = []

            for part in message.parts:
                if isinstance(part, TextPart):
                    text_parts.append(part.content)
                elif isinstance(part, ToolCallPart):
                    args = part.args
                    if isinstance(args, dict):
                        args = json.dumps(args)
                    tool_calls.append({
                        "id": part.tool_call_id,
                        "type": "function",
                        "function": {
                            "name": part.tool_name,
                            "arguments": args or "",
                        },
                    })

            msg: dict[str, Any] = {"role": "assistant"}
            if text_parts:
                msg["content"] = "\n".join(text_parts)
            if tool_calls:
                msg["tool_calls"] = tool_calls
            result.append(msg)

    return result


def append_capture(capture_file: Path, messages: list[ModelMessage]) -> None:
    """Append a conversation as a single JSONL line to the capture file."""
    converted = _convert_messages(messages)
    if not converted:
        return

    record = {"messages": converted}
    with open(capture_file, "a") as f:
        f.write(json.dumps(record) + "\n")

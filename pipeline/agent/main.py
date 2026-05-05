import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPServerSSE
from pydantic_ai.messages import TextPart, ToolCallPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from capture import append_capture
from settings import Settings


def _build_model(settings: Settings) -> OpenAIChatModel:   
    provider = OpenAIProvider(
        base_url=str(settings.model_base_url),
        api_key=settings.model_api_key,
    )
    return OpenAIChatModel(settings.model_name, provider=provider)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings() # type: ignore

    # Initialize the Home Assistant MCP SSE tool
    ha_mcp = MCPServerSSE(
        url=f"{settings.ha_url}mcp_server/sse",
        headers={"Authorization": f"Bearer {settings.ha_token}"},
    )

    # Construct the Pydantic AI agent w/ model and tools
    agent = Agent(
        model=_build_model(settings),
        toolsets=[ha_mcp],
        system_prompt=(
            "You are a helpful home automation assistant. "
            "You can control smart home devices and answer questions about the home "
            "using the Home Assistant tools available to you."
        ),
    )

    # Store settings and agent in app state
    app.state.settings = settings
    app.state.agent = agent

    async with agent:
        yield


app = FastAPI(title="Home Assistant AI Agent", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


def _tool_call_key(part: ToolCallPart) -> tuple[str, str]:
    args = part.args
    if isinstance(args, dict):
        args_str = json.dumps(args, sort_keys=True)
    else:
        args_str = args or ""
    return (part.tool_name, args_str)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request):
    agent: Agent = request.app.state.agent
    settings: Settings = request.app.state.settings

    seen_tool_calls: set[tuple[str, str]] = set()
    last_text = ""
    duplicate_detected = False

    # Iterate over the nodes of the response
    # If two duplicate tool calls are present,
    # break early. Small LLMs tends to get stuck
    # in a loop, so this is a simple heuristic to break
    # it out of the loop.
    async with agent.iter(req.message) as run:
        async for node in run:
            if not Agent.is_call_tools_node(node):
                continue
            for part in node.model_response.parts:
                if isinstance(part, TextPart):
                    last_text = part.content
                elif isinstance(part, ToolCallPart):
                    key = _tool_call_key(part)
                    if key in seen_tool_calls:
                        duplicate_detected = True
                    else:
                        seen_tool_calls.add(key)
            if duplicate_detected:
                break

        messages = run.ctx.state.message_history
        append_capture(settings.capture_file, messages)

        if duplicate_detected:
            response = last_text or "Stopped: agent repeated an identical tool call."
            return ChatResponse(response=response)

        return ChatResponse(response=run.result.output)


@app.get("/health")
async def health():
    return {"status": "ok"}

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPServerSSE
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


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request):
    agent: Agent = request.app.state.agent
    settings: Settings = request.app.state.settings
    result = await agent.run(req.message)
    append_capture(settings.capture_file, result.all_messages())
    return ChatResponse(response=result.output)


@app.get("/health")
async def health():
    return {"status": "ok"}

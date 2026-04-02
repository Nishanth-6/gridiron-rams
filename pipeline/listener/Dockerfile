FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Pre-download ML models so the container starts fast
# Note, the following line will not read the settings in the settings.py file,
# so it uses the default "base" model. If you change the default model, update this line.
RUN uv run python -c "import whisper; whisper.load_model('base')"
RUN uv run python -c "from openwakeword.model import Model; Model()"

COPY . .

CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]

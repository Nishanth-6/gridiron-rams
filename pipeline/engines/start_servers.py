#!/usr/bin/env python3
"""Launch the Gemma and Whisper TRT servers in one process."""

from __future__ import annotations

import asyncio
import logging
import sys

import uvicorn

from settings import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("startup")


class EnginesMissing(RuntimeError):
    """Raised when required TRT artifacts are not present on disk."""


def check_gemma_ready() -> None:
    if settings.gemma_model_dir.is_dir() and settings.gemma_engine_path.is_file():
        logger.info("Gemma artifacts found at %s", settings.gemma_engine_path)
        return

    raise EnginesMissing(
        f"Gemma artifacts missing (expected {settings.gemma_engine_path} "
        f"and model dir {settings.gemma_model_dir}). "
        "Run `make gemma` from the repo root to build them."
    )


def check_whisper_ready() -> None:
    engine_name = settings.whisper_engine
    engine_dir = settings.whisper_engine_dir()
    encoder = engine_dir / "encoder.trt"
    decoder = engine_dir / "decoder.trt"

    if encoder.is_file() and decoder.is_file():
        logger.info("Whisper artifacts found for '%s' at %s", engine_name, engine_dir)
        return

    raise EnginesMissing(
        f"Whisper artifacts missing for '{engine_name}' (expected {encoder} "
        f"and {decoder}). "
        f"Run `make whisper ARGS='--models {engine_name}'` from the repo root."
    )


async def serve_all() -> None:
    # Import after artifacts exist so the modules' lifespan handlers can load them.
    from gemma_engine_serve import app as gemma_app
    from whisper_engine_serve import app as whisper_app

    gemma = uvicorn.Server(uvicorn.Config(
        gemma_app,
        host=settings.server_host,
        port=settings.gemma_server_port,
        log_config=None,
    ))
    whisper = uvicorn.Server(uvicorn.Config(
        whisper_app,
        host=settings.server_host,
        port=settings.whisper_server_port,
        log_config=None,
    ))

    logger.info("launching Gemma server on :%d", settings.gemma_server_port)
    logger.info("launching Whisper server on :%d", settings.whisper_server_port)
    await asyncio.gather(gemma.serve(), whisper.serve())


def main() -> None:
    try:
        check_gemma_ready()
        check_whisper_ready()
    except EnginesMissing as e:
        logger.error("%s", e)
        sys.exit(1)
    asyncio.run(serve_all())


if __name__ == "__main__":
    main()

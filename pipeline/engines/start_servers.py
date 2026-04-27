#!/usr/bin/env python3
"""Launch the Gemma and Whisper TRT servers in one process."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys

import uvicorn

from config import (
    GEMMA_BUILD_DIR,
    GEMMA_BUILD_SCRIPT,
    WHISPER_BUILD_DIR,
    WHISPER_BUILD_SCRIPT,
    settings,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("startup")


def ensure_gemma_ready() -> None:
    if settings.gemma_model_dir.is_dir() and settings.gemma_engine_path.is_file():
        logger.info("Gemma artifacts found at %s", settings.gemma_engine_path)
        return

    logger.info("Gemma artifacts missing. Running build: %s", GEMMA_BUILD_SCRIPT)
    subprocess.run(
        ["bash", str(GEMMA_BUILD_SCRIPT)],
        cwd=GEMMA_BUILD_DIR,
        env={**os.environ, "PYTHON": settings.engine_python},
        check=True,
    )

    if not (settings.gemma_model_dir.is_dir() and settings.gemma_engine_path.is_file()):
        logger.error("Gemma artifacts still missing after build (expected %s)", settings.gemma_engine_path)
        sys.exit(1)


def ensure_whisper_ready() -> None:
    engine_name = settings.whisper_engine
    engine_dir = settings.whisper_engine_dir()
    encoder = engine_dir / "encoder.trt"
    decoder = engine_dir / "decoder.trt"

    if encoder.is_file() and decoder.is_file():
        logger.info("Whisper artifacts found for '%s' at %s", engine_name, engine_dir)
        return

    logger.info("Whisper artifacts missing for '%s'. Running build: %s", engine_name, WHISPER_BUILD_SCRIPT)
    subprocess.run(
        ["bash", str(WHISPER_BUILD_SCRIPT), "--models", engine_name],
        cwd=WHISPER_BUILD_DIR,
        env={**os.environ, "PYTHON": settings.engine_python},
        check=True,
    )

    if not (encoder.is_file() and decoder.is_file()):
        logger.error("Whisper artifacts still missing after build (expected %s)", encoder)
        sys.exit(1)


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
    ensure_gemma_ready()
    ensure_whisper_ready()
    asyncio.run(serve_all())


if __name__ == "__main__":
    main()

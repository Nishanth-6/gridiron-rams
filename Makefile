SHELL := /usr/bin/env bash

PIPELINE_DIR := pipeline
COMPOSE      := docker compose

# Target platform for the engines container. Override per-device:
#   make engines-image PLATFORM=thor
#   make up PLATFORM=thor
# Supported: jetson (default, l4t-jetpack r36.4.0), thor (NGC pytorch:25.08-py3).
PLATFORM ?= jetson

ifeq ($(PLATFORM),thor)
ENGINE_DOCKERFILE := pipeline/engines/Dockerfile.thor
else ifeq ($(PLATFORM),jetson)
ENGINE_DOCKERFILE := pipeline/engines/Dockerfile
else
$(error Unknown PLATFORM '$(PLATFORM)' — expected 'jetson' or 'thor')
endif
export ENGINE_DOCKERFILE

GEMMA_BUILD_CT   := /project/pipeline/engines/build/gemma
WHISPER_BUILD_CT := /project/pipeline/engines/build/whisper

# Which Whisper sizes to build. Space-separated names (tiny small medium large-v3),
# or the literal "all" to build every size. Override with:
#   make whisper WHISPER_MODELS="tiny small"
#   make whisper WHISPER_MODELS=all
WHISPER_MODELS ?= small

# Run a one-shot command in the engines image. Bind-mounts the host
# pipeline/engines/ tree so edits to build scripts don't require rebuilding
# the image. Engine outputs persist on the host via the engines volume
# already wired into docker-compose.yml.
ENGINES_RUN = cd $(PIPELINE_DIR) && $(COMPOSE) run --rm --no-deps \
    -v $(CURDIR)/pipeline/engines:/project/pipeline/engines \
    engines bash -c

.PHONY: help engines gemma whisper engines-image up down logs

help:
	@echo "Targets:"
	@echo "  engines        Build all TensorRT engines (gemma + whisper)"
	@echo "  gemma          Build the Gemma TensorRT engine"
	@echo "  whisper        Build the Whisper TensorRT engine(s)"
	@echo "  engines-image  Build the engines container image"
	@echo "  up             Run the pipeline (docker compose up)"
	@echo "  down           Stop the pipeline (docker compose down)"
	@echo "  logs           Tail pipeline logs"
	@echo ""
	@echo "Platform is controlled by PLATFORM (default: jetson). For AGX Thor:"
	@echo "  make engines-image PLATFORM=thor"
	@echo "  make up PLATFORM=thor"
	@echo ""
	@echo "Whisper sizes are controlled by WHISPER_MODELS (default: small):"
	@echo "  make whisper WHISPER_MODELS=\"tiny small\""
	@echo "  make whisper WHISPER_MODELS=all"
	@echo ""
	@echo "Existing engines are skipped. Force rebuild with ARGS=--force, e.g.:"
	@echo "  make gemma ARGS=--force"
	@echo "  make whisper ARGS=--force"
	@echo ""
	@echo "Forward extra flags with ARGS=..., e.g.:"
	@echo "  make up ARGS=-d"

engines-image:
	cd $(PIPELINE_DIR) && $(COMPOSE) build engines

engines: gemma whisper

gemma: engines-image
	$(ENGINES_RUN) "cd $(GEMMA_BUILD_CT) && ./build.sh $(ARGS)"

whisper: engines-image
ifeq ($(WHISPER_MODELS),all)
	$(ENGINES_RUN) "cd $(WHISPER_BUILD_CT) && ./build.sh $(ARGS)"
else
	$(ENGINES_RUN) "cd $(WHISPER_BUILD_CT) && ./build.sh --models $(WHISPER_MODELS) $(ARGS)"
endif

up:
	cd $(PIPELINE_DIR) && $(COMPOSE) up $(ARGS)

down:
	cd $(PIPELINE_DIR) && $(COMPOSE) down $(ARGS)

logs:
	cd $(PIPELINE_DIR) && $(COMPOSE) logs -f $(ARGS)

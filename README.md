# gridiron-rams

Source code for the Gridiron Rams project, locally hosted Jarvis for HomeAssistant smart home control.

## Getting started
Prerequisites:
- NVIDIA Jetson Nano Super (recommened) or Jetson AGX Thor
- Docker, Jetpack, and NVIDIA Container Toolkit installed on the Jetson device

## Running the project
By default, all `make` targets build for the Jetson (Nano Super / Orin) using
`nvcr.io/nvidia/l4t-jetpack:r36.4.0`. To target the AGX Thor instead, append
`PLATFORM=thor` to any target, this swaps the engines container to
`nvcr.io/nvidia/pytorch:25.08-py3` and uses `pipeline/engines/req.thor.txt`:
```bash
make engines-image PLATFORM=thor
make engines PLATFORM=thor
make up PLATFORM=thor
```
0. Copy the .env example file and fill in your HomeAssistant token (see step 3):
```bash
cp pipeline/.env.example pipeline/.env
```

1. Build the engine serving Docker image:
```bash
make engines-image
```
The image is ~21.3GB, so this may take some time to build.

2. Build the TensorRT engines:
```bash
make engines
```
This will build the TensorRT engines for the fine-tunned Gemma model and the Whisper (small) model.
You can also build the engines separately:
```bash
make gemma-engine
make whisper-engine
```
You can specify what size of Whisper model to build by setting the `WHISPER_MODEL` environment variable:
```bash
make whisper WHISPER_MODELS="tiny small"
make whisper WHISPER_MODELS=all # This will take a very long time to build all the engines
```

3. Spin up HomeAssistant
On first start, HomeAssistant needs to be set up with a user account and password (we use `rams` for both). 
Additionally, you will need to create a new Long-Lived Access Token for the HomeAssistant API and add it to the `.env` file as `HA_TOKEN`.

```bash
cd pipeline && docker compose up homeassistant
```

Once HomeAssistant is up and running, you can access the dashboard at `http://<JETSON_IP_ADDRESS>:8123`.
Once you completed the setup, navigate to your user profile in the bottom left of the HomeAssistant dashboard, go to the "Security" tab, and scroll down to the "Long-Lived Access Tokens" section. Click on "Create Token", give it a name (e.g., "MCP"), and copy the generated token. Then, add this token to the `.env` file inside the `pipeline` directory as follows:
```env
HA_TOKEN=your_generated_token_here
```

4. Spin up all other services:
```bash
make up
```
or,
```bash
cd pipeline && docker compose up -d
```
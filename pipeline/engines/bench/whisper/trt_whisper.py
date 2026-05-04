"""
trt_whisper.py
==============
TensorRT fp16 inference for Whisper.
Loads encoder.trt + decoder.trt (built by the whisper_trt/ pipeline)
and runs greedy autoregressive decoding, returning the same
(text, ttft_s, total_s, n_tokens) tuple as the HF backend.

The decoder is stateless (no KV cache) — simpler, traceable, and fast
enough for Whisper's short output sequences (≤ 256 tokens).
"""

import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch


# ── Single-engine inferencer (mirrors GemmaEngine from test_gemma_trt.py) ────

class _TRTEngine:
    """Wraps one TRT engine. Accepts and returns torch CUDA tensors."""

    def __init__(self, engine_path: Path, trt, runtime):
        print(f"    [TRT] Loading {engine_path.name} …")
        with open(engine_path, "rb") as f:
            self.engine  = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream  = torch.cuda.Stream()

        # Catalogue inputs / outputs
        self.inputs  = {}
        self.outputs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.inputs[name]  = i
            else:
                self.outputs[name] = i

    def infer(self, feed: dict) -> dict:
        """
        feed  : {name: torch.Tensor (any device, any dtype)}
        return: {name: torch.Tensor (CUDA fp32)}
        """
        import tensorrt as trt

        # Bind inputs
        for name, tensor in feed.items():
            t = tensor.to(device="cuda", dtype=_trt_to_torch_dtype(
                self.engine.get_tensor_dtype(name)))
            self.context.set_input_shape(name, list(t.shape))
            self.context.set_tensor_address(name, t.data_ptr())
            feed[name] = t   # keep reference alive

        # Allocate + bind outputs
        results = {}
        for name in self.outputs:
            shape   = tuple(self.context.get_tensor_shape(name))
            dtype   = _trt_to_torch_dtype(self.engine.get_tensor_dtype(name))
            out     = torch.empty(shape, dtype=dtype, device="cuda")
            self.context.set_tensor_address(name, out.data_ptr())
            results[name] = out

        ok = self.context.execute_async_v3(
            stream_handle=self.stream.cuda_stream
        )
        if not ok:
            raise RuntimeError("TRT execute_async_v3 returned False")
        self.stream.synchronize()
        return results


def _trt_to_torch_dtype(trt_dtype):
    import tensorrt as trt
    mapping = {
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF:  torch.float16,
        trt.DataType.INT32: torch.int32,
        trt.DataType.INT64: torch.int64,
        trt.DataType.BOOL:  torch.bool,
    }
    return mapping.get(trt_dtype, torch.float32)


# ── Whisper TRT runner ────────────────────────────────────────────────────────

class WhisperTRT:
    """
    End-to-end Whisper transcription with TRT fp16 engines.

    Parameters
    ----------
    engine_dir    : directory with encoder.trt + decoder.trt
    processor     : WhisperProcessor (HF) for feature extraction + tokenisation
    device        : torch.device("cuda")
    max_new_tokens: int
    language      : str  e.g. "english"
    task          : str  "transcribe" or "translate"
    """

    def __init__(
        self,
        engine_dir,
        processor,
        device: torch.device,
        max_new_tokens: int = 256,
        language: str = "english",
        task: str = "transcribe",
    ):
        import tensorrt as trt

        self.processor      = processor
        self.device         = device
        self.max_new_tokens = max_new_tokens

        engine_dir = Path(engine_dir)
        logger     = trt.Logger(trt.Logger.WARNING)
        runtime    = trt.Runtime(logger)

        self._enc = _TRTEngine(engine_dir / "encoder.trt", trt, runtime)
        self._dec = _TRTEngine(engine_dir / "decoder.trt", trt, runtime)

        # Logit suppression & generation tokens (mirrors HF generate)
        from transformers import GenerationConfig
        gen_cfg = GenerationConfig.from_pretrained(
            processor.tokenizer.name_or_path
        )

        # Build forced prefix token ids (language + task tokens)
        # Whisper uses <|startoftranscript|> (decoder_start_token_id, 50258)
        # as the first decoder token — NOT bos_token_id (50257 = <|endoftext|>).
        forced = processor.get_decoder_prompt_ids(language=language, task=task)
        decoder_start_id = gen_cfg.decoder_start_token_id
        self._prefix = [decoder_start_id] + [t for _, t in forced]
        self._eos    = processor.tokenizer.eos_token_id
        self._suppress_tokens       = list(gen_cfg.suppress_tokens or [])
        self._begin_suppress_tokens = list(gen_cfg.begin_suppress_tokens or [])
        self._no_ts_id              = gen_cfg.no_timestamps_token_id

        print(f"    [TRT] Ready — prefix={self._prefix}")

    # ── encode ────────────────────────────────────────────────────────────────

    def _encode(self, audio_array: np.ndarray, sampling_rate: int) -> torch.Tensor:
        feats = self.processor(
            audio_array,
            sampling_rate=sampling_rate,
            return_tensors="pt",
        ).input_features.to(torch.float32)   # encoder was exported fp32
        out = self._enc.infer({"input_features": feats})
        return out["encoder_hidden_states"]   # (1, 1500, d_model)

    # ── greedy decode ─────────────────────────────────────────────────────────

    def transcribe(
        self,
        audio_array: np.ndarray,
        sampling_rate: int,
    ) -> Tuple[str, float, float, int]:
        """Returns (text, ttft_s, total_s, n_tokens)."""

        torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        enc_hidden = self._encode(audio_array, sampling_rate)   # (1, 1500, d)

        # Prime the decoder with the forced prefix
        generated = list(self._prefix)
        ttft_s    = None
        n_tokens  = 0

        for _ in range(self.max_new_tokens):
            input_ids = torch.tensor([generated], dtype=torch.int64)
            dec_out   = self._dec.infer({
                "input_ids":             input_ids,
                "encoder_hidden_states": enc_hidden,
            })
            # logits: (1, seq, vocab) — take last position
            logits      = dec_out["logits"]
            next_logits = logits[0, -1]

            # Whisper logit suppression (mirrors HF generate behaviour)
            if self._suppress_tokens:
                next_logits[self._suppress_tokens] = float('-inf')
            if n_tokens == 0 and self._begin_suppress_tokens:
                next_logits[self._begin_suppress_tokens] = float('-inf')
            if self._no_ts_id is not None:
                next_logits[self._no_ts_id:] = float('-inf')

            next_token = int(next_logits.argmax())

            if ttft_s is None:
                torch.cuda.synchronize(self.device)
                ttft_s = time.perf_counter() - t_start

            generated.append(next_token)
            n_tokens += 1

            if next_token == self._eos:
                break

        torch.cuda.synchronize(self.device)
        total_s = time.perf_counter() - t_start

        # Decode only the newly generated tokens (skip prefix)
        new_ids = generated[len(self._prefix):]
        text    = self.processor.tokenizer.decode(
            new_ids, skip_special_tokens=True
        ).strip()

        return text, (ttft_s or total_s), total_s, n_tokens

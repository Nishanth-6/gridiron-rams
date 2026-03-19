import numpy as np
import soundfile as sf
import librosa
import torch

from openwakeword.model import Model
from silero_vad import load_silero_vad, get_speech_timestamps


def load_audio_mono_16k(path: str, sr: int = 16000) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sr, mono=True)
    return audio.astype(np.float32)


def float_to_int16(audio: np.ndarray) -> np.ndarray:
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767).astype(np.int16)


def extract_hey_jarvis_segment(
    wav_path: str,
    out_path: str = "command.wav",
    wakeword_key: str = "hey_jarvis",
    ww_threshold: float = 0.5,
    sample_rate: int = 16000,
    chunk_ms: int = 80,         # safer for openWakeWord than 64 ms
    pre_roll_s: float = 0.8,
    silence_stop_s: float = 2.0,
    debug_keys: bool = True,
):
    audio = load_audio_mono_16k(wav_path, sr=sample_rate)

    chunk = int(sample_rate * (chunk_ms / 1000.0))
    pre_roll = int(sample_rate * pre_roll_s)

    # Load bundled/default wakeword models
    ww_model = Model()
    vad_model = load_silero_vad()

    triggered = False
    trigger_sample = None
    actual_wakeword_key = wakeword_key

    # Probe once so you can see the exact score keys your version returns
    if debug_keys:
        probe = np.zeros(chunk, dtype=np.int16)
        probe_scores = ww_model.predict(probe)
        print("Available wakeword keys:", list(probe_scores.keys()))

        # If the requested key isn't present, try a few common variants
        if wakeword_key not in probe_scores:
            lower_map = {k.lower(): k for k in probe_scores.keys()}
            candidates = [
                wakeword_key,
                wakeword_key.lower(),
                wakeword_key.replace("_", " "),
                wakeword_key.replace(" ", "_"),
                "hey jarvis",
                "hey_jarvis",
            ]
            for candidate in candidates:
                if candidate.lower() in lower_map:
                    actual_wakeword_key = lower_map[candidate.lower()]
                    break

        print(f"Using wakeword key: {actual_wakeword_key}")

    # 1) Scan audio in chunks until wake word triggers
    for i in range(0, len(audio) - chunk, chunk):
        frame_f32 = audio[i:i + chunk]
        frame_i16 = float_to_int16(frame_f32)

        scores = ww_model.predict(frame_i16)
        score = float(scores.get(actual_wakeword_key, 0.0))

        if score >= ww_threshold:
            triggered = True
            trigger_sample = i
            print(f"Wake word score {score:.3f} at {i / sample_rate:.2f}s")
            break

    if not triggered:
        print("No wake word detected.")
        return None

    seg_start = max(0, trigger_sample - pre_roll)

    # 2) Walk forward and stop after enough consecutive silence
    silence_needed = int(sample_rate * silence_stop_s)
    silence_run = 0
    vad_window = chunk
    end = len(audio)

    for j in range(trigger_sample, len(audio) - vad_window, vad_window):
        frame = audio[j:j + vad_window]

        speech = get_speech_timestamps(
            torch.from_numpy(frame),
            vad_model,
            sampling_rate=sample_rate
        )

        if len(speech) == 0:
            silence_run += vad_window
        else:
            silence_run = 0

        if silence_run >= silence_needed:
            end = j + vad_window
            break

    segment = audio[seg_start:end]

    sf.write(out_path, segment, sample_rate)
    print(f"Wake word at sample {trigger_sample} ({trigger_sample / sample_rate:.2f}s)")
    print(f"Saved segment: {out_path} ({(end - seg_start) / sample_rate:.2f}s)")

    return {
        "trigger_time_s": trigger_sample / sample_rate,
        "start_time_s": seg_start / sample_rate,
        "end_time_s": end / sample_rate,
        "out_path": out_path,
        "wakeword_key_used": actual_wakeword_key,
    }


if __name__ == "__main__":
    info = extract_hey_jarvis_segment(
        wav_path="Jarvis_kitchen_light_off.wav",
        out_path="command.wav",
        wakeword_key="hey_jarvis",
        ww_threshold=0.5,
        pre_roll_s=0.8,
        silence_stop_s=2.0,
        debug_keys=True,
    )

    if info:
        print(info)

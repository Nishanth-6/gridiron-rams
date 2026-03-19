import whisper
import json

def process_command(audio_path, start_time, end_time, trigger_time):
    model = whisper.load_model("base")
    result = model.transcribe(audio_path)

    text = result["text"].lower().strip()

    # Remove wake word
    wake_word = "hey jarvis"
    if text.startswith(wake_word):
        command = text.replace(wake_word, "", 1).strip()
    else:
        command = text

    output = {
        "wake_word": wake_word,
        "command": command,
        "raw_text": text,
        "timestamps": {
            "trigger_time": trigger_time,
            "start_time": start_time,
            "end_time": end_time,
            "duration": end_time - start_time
        }
    }

    return output


# Example usage (values from your earlier extraction step)
data = process_command(
    audio_path="command.wav",
    start_time=12.1,
    end_time=16.3,
    trigger_time=12.8
)

with open("command.json", "w") as f:
    json.dump(data, f, indent=2)

print(json.dumps(data, indent=2))

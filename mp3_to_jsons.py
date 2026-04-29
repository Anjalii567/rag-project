import whisper
import json
import os

# Model load (agar system weak hai to "base" use kar)
model = whisper.load_model("base")

# Folder paths
audio_folder = "audios"
json_folder = "jsons"

# Ensure json folder exists
os.makedirs(json_folder, exist_ok=True)

# Audio files read
audios = os.listdir(audio_folder)

for audio in audios:
    if "_" in audio:
        number = audio.split("_")[0]
        title = audio.split("_")[1].replace(".mp3", "").replace(".mp4", "")

        print(f"Processing: {number} - {title}")

        try:
            result = model.transcribe(
                audio=os.path.join(audio_folder, audio),
                language="hi",
                task="translate",
                word_timestamps=False
            )

            chunks = []
            for segment in result["segments"]:
                chunks.append({
                    "number": number,
                    "title": title,
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"]
                })

            chunks_with_metadata = {
                "chunks": chunks,
                "text": result["text"]
            }

            # Save JSON
            output_file = os.path.join(json_folder, f"{audio}.json")
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(chunks_with_metadata, f, ensure_ascii=False, indent=4)

            print(f"Saved: {output_file}")

        except Exception as e:
            print(f"Error processing {audio}: {e}")
import whisper
import json
import os
import subprocess

print("🔄 Model load ho raha hai...")
model = whisper.load_model("base")  # Smaller model - tez hai

video_path = r"C:/Users/ASUS/OneDrive/rag project/videos/WhatsApp Video 2026-04-13 at 7.25.33 PM.mp4"

if not os.path.exists(video_path):
    print(f"❌ File nahi mila: {video_path}")
    exit(1)

wav_path = os.path.join(os.path.dirname(video_path), "temp_audio.wav")

if not os.path.exists(wav_path):
    print("🔧 MP4 se WAV banaya ja raha hai...")
    try:
        subprocess.run(["ffmpeg", "-y", "-i", video_path, "-ar", "16000", "-ac", "1", wav_path], check=True)
    except Exception as e:
        print("❌ FFmpeg conversion failed:", e)
        exit(1)

print("✅ Model load ho gya")
print("🎬 Audio transcribe ho raha hai...")

try:
    result = model.transcribe(wav_path, language="hi", task="translate", fp16=False)
except Exception as e:
    print("❌ Transcription failed:", e)
    exit(1)

print("✅ Transcription complete!")

chunks = []
for segment in result.get("segments", []):
    chunks.append({
        "start": segment["start"],
        "end": segment["end"],
        "text": segment["text"]
    })

print(f"📝 Total chunks: {len(chunks)}")
print(chunks)

with open("output.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=4)

print("✅ Kaam ho gya! 'output.json' file check karein.")
import whisper

model = whisper.load_model("medium")
result = model.transcribe("Sound.wav", language="am", initial_prompt="እባክህ ይህን አማርኛ ያድምጡ።")
print(result["text"])

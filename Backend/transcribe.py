"""Transcribe an Amharic audio file with Whisper-small (+ optional LoRA adapter).

Prints the text, or JSON with --json, so the next step (for example sign
extraction for an IMCI decision) can read it.

    python Backend/transcribe.py Sound.wav --adapter runs/whisper-small-am-lora/adapter
"""
import argparse
import json

import torch

from common import BASE_MODEL, load_model, load_processor
from evaluate_wer import transcribe_batch


def transcribe_file(path, model, processor, device):
    import librosa

    audio, _ = librosa.load(path, sr=16000)
    # Whisper reads 30 s windows; cut longer audio into 30 s chunks.
    chunk = 30 * 16000
    pieces = [audio[i : i + chunk] for i in range(0, len(audio), chunk)] or [audio]
    return " ".join(t.strip() for t in transcribe_batch(model, processor, pieces, device))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--model_name", default=BASE_MODEL)
    p.add_argument("--adapter", default=None)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = load_processor(args.model_name)
    model = load_model(args.model_name, adapter=args.adapter).to(device).eval()
    text = transcribe_file(args.audio, model, processor, device)
    print(json.dumps({"audio": args.audio, "text": text}, ensure_ascii=False) if args.json else text)


if __name__ == "__main__":
    main()

"""Measure accuracy on your own recordings.

Put each recording next to a text file with what was really said:
    samples/note1.ogg   samples/note1.txt
Write numbers as words (ሁለት ሺህ, not 2000), because the local Amharic model does.

    python evaluate.py samples --language am --engines local elevenlabs
"""
import argparse
import csv
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

import engines  # noqa: E402
from amharic import normalize  # noqa: E402
from audio import SAMPLE_RATE, load_audio  # noqa: E402


def edits(reference, hypothesis):
    """Smallest number of insertions, deletions and substitutions."""
    row = list(range(len(hypothesis) + 1))
    for i, r in enumerate(reference, 1):
        diagonal, row[0] = row[0], i
        for j, h in enumerate(hypothesis, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (r != h))
    return row[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--language", choices=["am", "en"], default="am")
    parser.add_argument("--engines", nargs="+", choices=["local", "elevenlabs"], default=["local"])
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    args = parser.parse_args()

    clips = []
    for text_file in sorted(args.folder.glob("*.txt")):
        audio = [p for p in args.folder.glob("*") if p.stem == text_file.stem and p.suffix != ".txt"]
        reference = normalize(text_file.read_text(encoding="utf-8"))
        if audio and reference:
            if re.search(r"\d", reference):
                print(f"Warning: {text_file.name} has digits. Write numbers as words.")
            clips.append((audio[0], reference))
        else:
            print(f"Skipped {text_file.name}: no matching recording, or the text is empty.")
    if not clips:
        sys.exit("No recordings with a matching .txt file were found.")

    rows = []
    print(f"\n{'engine':<12}{'clips':>6}{'wrong words':>14}{'wrong letters':>15}{'speed':>18}")
    for engine in args.engines:
        word_errors = word_total = char_errors = char_total = 0
        audio_seconds = work_seconds = 0.0
        for path, reference in clips:
            samples = load_audio(path)
            if not work_seconds:
                engines.transcribe(samples[: SAMPLE_RATE], args.language, engine)  # load first, so it isn't timed
            started = time.perf_counter()
            words = engines.transcribe(samples, args.language, engine)
            work_seconds += time.perf_counter() - started
            audio_seconds += len(samples) / SAMPLE_RATE
            heard = normalize(" ".join(w.text for w in words))
            errors = edits(reference.split(), heard.split())
            word_errors += errors
            word_total += len(reference.split())
            char_errors += edits(reference, heard)
            char_total += len(reference)
            rows.append([engine, path.name, f"{errors / len(reference.split()):.3f}", reference, heard])
        print(f"{engine:<12}{len(clips):>6}{word_errors / word_total:>13.1%}{char_errors / char_total:>15.1%}"
              f"{audio_seconds / work_seconds:>11.1f}x real time")

    with args.output.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(["engine", "file", "word_error_rate", "really_said", "heard"])
        writer.writerows(rows)
    print(f"\nEvery clip, side by side: {args.output}")


if __name__ == "__main__":
    main()

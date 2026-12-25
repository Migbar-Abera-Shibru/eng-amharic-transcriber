"""Turn any audio or video file into 16 kHz mono samples, and cut long audio at quiet points."""
import shutil
import subprocess

import numpy as np

SAMPLE_RATE = 16_000


class AudioError(ValueError):
    """The file could not be read as audio."""


def load_audio(path):
    """Decode a file with ffmpeg. Handles wav, mp3, m4a, webm, Telegram/WhatsApp .ogg, mp4..."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed. See README.md, step 1.")
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn",
         "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True,
    )
    samples = np.frombuffer(result.stdout, dtype=np.float32)
    if len(samples) < SAMPLE_RATE // 10:
        raise AudioError("No readable audio in this file.")
    return samples


def split_on_quiet(samples, min_s=8.0, max_s=20.0, frame_s=0.05):
    """Yield (start_seconds, samples) pieces no longer than max_s.

    Each cut is made at the quietest moment between min_s and max_s, so words are
    rarely cut in half.
    """
    frame = int(frame_s * SAMPLE_RATE)
    start = 0
    while len(samples) - start > max_s * SAMPLE_RATE:
        low = start + int(min_s * SAMPLE_RATE)
        high = start + int(max_s * SAMPLE_RATE)
        window = samples[low:high]
        frames = window[: len(window) // frame * frame].reshape(-1, frame)
        energy = (frames ** 2).mean(axis=1)
        # Smooth over 5 frames so one quiet instant inside a word does not win.
        energy = np.convolve(np.pad(energy, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        cut = low + int(energy.argmin()) * frame + frame // 2
        yield start / SAMPLE_RATE, samples[start:cut]
        start = cut
    yield start / SAMPLE_RATE, samples[start:]


def is_silent(samples, threshold=0.001):
    return float(np.sqrt((samples ** 2).mean())) < threshold

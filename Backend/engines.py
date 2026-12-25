"""Speech engines. Each one takes 16 kHz samples and returns a list of Word."""
import io
import logging
import os
import threading
import wave
from dataclasses import dataclass

import numpy as np

from audio import SAMPLE_RATE, is_silent, split_on_quiet

log = logging.getLogger("uvicorn.error")


@dataclass
class Word:
    text: str
    start: float
    end: float


class EngineError(RuntimeError):
    """The engine could not be started or reached. The message is safe to show to the user."""


class AmharicEngine:
    """SaarAI/Amharic-ASR-v1: a local model trained on noisy and telephone Amharic speech.

    Output has no punctuation, and numbers are written as words.
    """

    def __init__(self, repo=None):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForCTC, Wav2Vec2CTCTokenizer

        repo = repo or os.getenv("AMHARIC_MODEL", "SaarAI/Amharic-ASR-v1")
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.model = AutoModelForCTC.from_pretrained(repo).eval().to(self.device)
            self.features = AutoFeatureExtractor.from_pretrained(repo)
            self.tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(repo)
            self.decoder = load_language_model(repo)
        except OSError as error:
            log.error("Loading %s failed: %s", repo, error)
            raise EngineError(
                f"Could not load {repo}. Accept its terms at https://huggingface.co/{repo}, "
                "then run `hf auth login`. See README.md, step 3."
            ) from error
        if self.decoder is None:
            log.warning("pyctcdecode or kenlm is missing: Amharic will have more mistakes.")

    def transcribe(self, samples):
        words = []
        for offset, piece in split_on_quiet(samples):
            if len(piece) < SAMPLE_RATE // 10 or is_silent(piece):
                continue
            inputs = self.features(piece, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            with self.torch.inference_mode():
                logits = self.model(**inputs.to(self.device)).logits[0].float().cpu()
            seconds_per_step = len(piece) / SAMPLE_RATE / len(logits)
            words += [Word(text, offset + start * seconds_per_step, offset + end * seconds_per_step)
                      for text, start, end in self.decode(logits) if text.strip()]
        return words

    def decode(self, logits):
        """Return (word, first step, last step) for each word."""
        if self.decoder is not None:
            _, _, word_steps, *_ = self.decoder.decode_beams(logits.numpy(), beam_width=100)[0]
            return [(text, start, end) for text, (start, end) in word_steps]
        decoded = self.tokenizer.decode(logits.argmax(-1), output_word_offsets=True)
        return [(w["word"], w["start_offset"], w["end_offset"]) for w in decoded.word_offsets]


def load_language_model(repo):
    """The word-level language model shipped with the Amharic model, or None if it can't be used.

    pyctcdecode is called directly because the Transformers wrapper for it is deprecated,
    and fails to load in Transformers 5.27.
    """
    try:
        import kenlm  # noqa: F401
        from pyctcdecode import BeamSearchDecoderCTC
    except ImportError:
        return None
    if not os.path.isdir(repo):
        from huggingface_hub import snapshot_download

        repo = snapshot_download(repo, allow_patterns=["language_model/*", "alphabet.json"])
    return BeamSearchDecoderCTC.load_from_dir(repo, unigram_encoding="utf-8")


class EnglishEngine:
    """Whisper through faster-whisper, which runs acceptably on a normal CPU."""

    def __init__(self, name=None):
        from faster_whisper import WhisperModel

        name = name or os.getenv("ENGLISH_MODEL", "small")
        try:
            self.model = WhisperModel(name, device="auto", compute_type="default")
        except Exception as error:
            raise EngineError(f"Could not load the English model '{name}': {error}") from error

    def transcribe(self, samples):
        segments, _ = self.model.transcribe(samples, language="en", word_timestamps=True, vad_filter=True)
        return [Word(w.word.strip(), w.start, w.end) for s in segments for w in s.words]


class ElevenLabsEngine:
    """Paid cloud API. The recording leaves this computer, so it only runs when chosen."""

    URL = "https://api.elevenlabs.io/v1/speech-to-text"

    def __init__(self, language):
        self.key = os.getenv("ELEVENLABS_API_KEY")
        if not self.key:
            raise EngineError("Set ELEVENLABS_API_KEY in Backend/.env to use ElevenLabs.")
        self.language = language

    def transcribe(self, samples):
        import httpx

        try:
            response = httpx.post(
                self.URL,
                headers={"xi-api-key": self.key},
                data={"model_id": os.getenv("ELEVENLABS_MODEL", "scribe_v2"), "language_code": self.language},
                files={"file": ("audio.wav", to_wav(samples), "audio/wav")},
                timeout=300,
            )
        except httpx.HTTPError as error:
            raise EngineError(f"Could not reach ElevenLabs: {error}") from error
        if response.status_code != 200:
            raise EngineError(f"ElevenLabs answered {response.status_code}: {response.text[:200]}")
        return [Word(w["text"].strip(), w["start"], w["end"])
                for w in response.json()["words"] if w["type"] == "word"]


def to_wav(samples):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


BUILDERS = {
    ("am", "local"): AmharicEngine,
    ("en", "local"): EnglishEngine,
    ("am", "elevenlabs"): lambda: ElevenLabsEngine("am"),
    ("en", "elevenlabs"): lambda: ElevenLabsEngine("en"),
}
_loaded = {}
_lock = threading.Lock()


def transcribe(samples, language, engine="local"):
    """Load the engine on first use, then run one recording at a time."""
    key = (language, engine)
    with _lock:
        if key not in _loaded:
            _loaded[key] = BUILDERS[key]()
        return _loaded[key].transcribe(samples)


def to_segments(words, max_gap=0.8, max_words=14):
    """Group words into short lines, starting a new one at each pause."""
    groups = []
    for word in words:
        if groups and word.start - groups[-1][-1].end <= max_gap and len(groups[-1]) < max_words:
            groups[-1].append(word)
        else:
            groups.append([word])
    return [{"start": round(g[0].start, 2), "end": round(g[-1].end, 2),
             "text": " ".join(w.text for w in g)} for g in groups]

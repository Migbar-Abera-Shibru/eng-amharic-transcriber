"""Checks everything around the speech models. No model is downloaded."""
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
import engines
from audio import SAMPLE_RATE, split_on_quiet
from engines import Word
from evaluate import edits, normalize

client = TestClient(app_module.app)


def tone(seconds):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class FakeEngine:
    def transcribe(self, samples):
        return [Word("ሰላም", 0.2, 0.6), Word("ነው", 0.7, 0.9), Word("ዋጋው", 2.5, 3.0)]


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(engines, "_loaded", {("am", "local"): FakeEngine()})


def post(data, language="am", **extra):
    return client.post("/api/transcribe", files={"file": ("note.wav", io.BytesIO(data))},
                       data={"language": language, **extra})


def test_page_is_served():
    assert "Voice Transcriber" in client.get("/").text


def test_transcribe(fake):
    body = post(engines.to_wav(tone(3))).json()
    assert body["duration"] == 3.0
    assert body["text"] == "ሰላም ነው ዋጋው"
    assert [s["text"] for s in body["segments"]] == ["ሰላም ነው", "ዋጋው"]
    assert body["segments"][1]["start"] == 2.5


def test_bad_uploads(fake):
    assert post(b"this is not audio").status_code == 400
    assert post(b"").status_code == 400
    assert post(b"0" * (10 * 1024 * 1024 + 1)).status_code == 413
    assert post(engines.to_wav(tone(1)), language="fr").status_code == 422


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.setattr(engines, "_loaded", {})
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    response = post(engines.to_wav(tone(1)), engine="elevenlabs")
    assert response.status_code == 503
    assert "ELEVENLABS_API_KEY" in response.json()["detail"]


def test_split_cuts_in_the_pause_and_loses_nothing():
    samples = np.concatenate([tone(15), np.zeros(SAMPLE_RATE, np.float32), tone(15)])
    pieces = list(split_on_quiet(samples))
    assert len(pieces) == 2
    assert 15 <= pieces[1][0] <= 16
    assert np.array_equal(np.concatenate([p for _, p in pieces]), samples)
    assert all(len(p) <= 20 * SAMPLE_RATE for _, p in split_on_quiet(tone(95)))


def test_scoring():
    assert normalize("ሠላም፣ ዓለም።") == normalize("ሰላም አለም")
    assert edits("a b c".split(), "a x c d".split()) == 2
    assert edits([], ["a"]) == 1


@pytest.mark.parametrize("with_lm", [True, False])
def test_amharic_engine_timestamps(tmp_path, monkeypatch, with_lm):
    """Runs the real loading and decoding code on a tiny untrained model with known output."""
    torch = pytest.importorskip("torch")
    from transformers import (SeamlessM4TFeatureExtractor, Wav2Vec2BertConfig, Wav2Vec2BertForCTC,
                              Wav2Vec2CTCTokenizer)

    vocab = {t: i for i, t in enumerate(["<pad>", "<unk>", "|", "ሰ", "ላ", "ም"])}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    tokenizer = Wav2Vec2CTCTokenizer(str(tmp_path / "vocab.json"), pad_token="<pad>", unk_token="<unk>",
                                     bos_token=None, eos_token=None, word_delimiter_token="|")
    tokenizer.save_pretrained(tmp_path)
    SeamlessM4TFeatureExtractor(feature_size=80, stride=2).save_pretrained(tmp_path)
    Wav2Vec2BertForCTC(Wav2Vec2BertConfig(
        vocab_size=6, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
        pad_token_id=0, bos_token_id=None, eos_token_id=None)).save_pretrained(tmp_path)
    if with_lm:
        pyctcdecode = pytest.importorskip("pyctcdecode")
        pytest.importorskip("kenlm")
        arpa = tmp_path / "tiny.arpa"
        arpa.write_text("""\\data\\
ngram 1=4
ngram 2=1

\\1-grams:
-1\t<unk>
-99\t<s>\t0
-1\t</s>
-0.5\tሰላም\t0

\\2-grams:
-0.3\t<s> ሰላም

\\end\\
""", encoding="utf-8")
        pyctcdecode.build_ctcdecoder(["", "⁇", " ", "ሰ", "ላ", "ም"], str(arpa), ["ሰላም"]).save_to_dir(str(tmp_path))
    else:
        monkeypatch.setattr(engines, "load_language_model", lambda repo: None)

    engine = engines.AmharicEngine(str(tmp_path))
    assert (engine.decoder is not None) == with_lm
    real_forward = engine.model.forward

    def speak(**inputs):
        """Say ሰላም from 1.0 s in every piece, keeping the real number of output steps."""
        out = real_forward(**inputs)
        steps = torch.zeros(out.logits.shape[1], dtype=torch.long)
        steps[50:56] = torch.tensor([3, 3, 4, 4, 5, 5])
        out.logits = torch.nn.functional.one_hot(steps, 6)[None].float() * 30
        return out
    monkeypatch.setattr(engine.model, "forward", speak)

    words = engine.transcribe(np.concatenate([tone(15), np.zeros(SAMPLE_RATE, np.float32), tone(15)]))
    assert [w.text for w in words] == ["ሰላም", "ሰላም"]
    assert words[0].start == pytest.approx(1.0, abs=0.05)
    assert words[1].start == pytest.approx(16.5, abs=0.55)  # second piece starts inside the pause
    assert 0.05 < words[0].end - words[0].start < 0.2

"""Shared pieces for fine-tuning and evaluating Whisper on Amharic FLEURS."""
from dataclasses import dataclass
from typing import Any, Dict, List

import torch

BASE_MODEL = "openai/whisper-small"
LANGUAGE = "amharic"
TASK = "transcribe"
FLEURS_REPO = "google/fleurs"
FLEURS_CONFIG = "am_et"
MAX_LABEL_TOKENS = 448  # Whisper's decoder limit


def load_fleurs(split: str, max_samples: int | None = None):
    """Load one split of Amharic FLEURS (16 kHz audio + transcription)."""
    from datasets import Audio, load_dataset

    ds = load_dataset(FLEURS_REPO, FLEURS_CONFIG, split=split, trust_remote_code=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_processor(model_name: str = BASE_MODEL):
    from transformers import WhisperProcessor

    return WhisperProcessor.from_pretrained(model_name, language=LANGUAGE, task=TASK)


def load_model(model_name: str = BASE_MODEL, adapter: str | None = None, merge: bool = True):
    """Base Whisper model, optionally with a LoRA adapter on top."""
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        if merge:
            model = model.merge_and_unload()
    set_amharic_generation(model)
    return model


def set_amharic_generation(model) -> None:
    gen = model.generation_config
    gen.language = LANGUAGE
    gen.task = TASK
    gen.forced_decoder_ids = None
    model.config.forced_decoder_ids = None


def prepare_example(batch: Dict[str, Any], processor) -> Dict[str, Any]:
    audio = batch["audio"]
    batch["input_features"] = processor.feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
    return batch


@dataclass
class SpeechSeq2SeqCollator:
    """Pads audio features and label ids; masks padding with -100."""

    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        inputs = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(inputs, return_tensors="pt")

        labels = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(labels, return_tensors="pt")
        label_ids = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # The model adds the start token itself, so drop it if the tokenizer added it.
        if (label_ids[:, 0] == self.decoder_start_token_id).all().item():
            label_ids = label_ids[:, 1:]
        batch["labels"] = label_ids
        return batch

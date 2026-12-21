"""Word and character error rate of Whisper on the Amharic FLEURS test split.

Baseline (no adapter):
    python Backend/evaluate_wer.py --out results/baseline.json
After fine-tuning:
    python Backend/evaluate_wer.py --adapter runs/whisper-small-am-lora/adapter --out results/lora.json
"""
import argparse
import csv
import json
import os
import time

import torch

from common import BASE_MODEL, load_fleurs, load_model, load_processor
from text_norm import normalize_amharic


def score(references, predictions, fold_homophones=False):
    import jiwer

    refs = [normalize_amharic(r, fold_homophones) for r in references]
    hyps = [normalize_amharic(h, fold_homophones) for h in predictions]
    # jiwer refuses empty references, so keep only pairs with a reference.
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    refs, hyps = [p[0] for p in pairs], [p[1] for p in pairs]
    return {
        "wer": jiwer.wer(refs, hyps),
        "cer": jiwer.cer(refs, hyps),
        "n": len(refs),
    }


def transcribe_batch(model, processor, arrays, device, max_new_tokens=225):
    feats = processor.feature_extractor(arrays, sampling_rate=16000, return_tensors="pt").input_features
    feats = feats.to(device, dtype=next(model.parameters()).dtype)
    with torch.no_grad():
        ids = model.generate(
            input_features=feats,
            language="amharic",
            task="transcribe",
            max_new_tokens=max_new_tokens,
        )
    return processor.batch_decode(ids, skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default=BASE_MODEL)
    p.add_argument("--adapter", default=None, help="folder saved by finetune.py")
    p.add_argument("--split", default="test")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--out", default="results/eval.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = load_processor(args.model_name)
    model = load_model(args.model_name, adapter=args.adapter).to(device).eval()
    if device == "cuda":
        model = model.half()

    ds = load_fleurs(args.split, args.max_samples)
    refs, hyps, ids = [], [], []
    start = time.time()
    for i in range(0, len(ds), args.batch_size):
        batch = ds[i : i + args.batch_size]
        hyps += transcribe_batch(model, processor, [a["array"] for a in batch["audio"]], device)
        refs += batch["transcription"]
        ids += batch["id"]
        print(f"{len(hyps)}/{len(ds)}", flush=True)
    elapsed = time.time() - start

    result = {
        "model": args.model_name,
        "adapter": args.adapter,
        "split": args.split,
        "device": device,
        "seconds": round(elapsed, 1),
        "plain": score(refs, hyps),
        "homophones_folded": score(refs, hyps, fold_homophones=True),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.splitext(args.out)[0] + "_predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "reference", "prediction"])
        w.writerows(zip(ids, refs, hyps))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

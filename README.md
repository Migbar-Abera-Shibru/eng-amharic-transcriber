# ENG-AMHARIC TRANSCRIBER
<img width="2492" height="1546" alt="Image" src="https://github.com/user-attachments/assets/0b0ec246-9368-4510-aaa8-25d86e6e1bda" />

Speech-to-text for Amharic, built on OpenAI's Whisper. The backend fine-tunes
Whisper-small on Amharic with LoRA and measures word error rate (WER) before
and after, so the gain from fine-tuning is a number rather than a guess.

## Project Structure

- `Backend/` - Python backend for audio processing
  - `finetune.py` - LoRA fine-tune of `openai/whisper-small` on Google's FLEURS Amharic (`am_et`)
  - `evaluate_wer.py` - WER and CER on the FLEURS test split, for the base model or a LoRA adapter
  - `transcribe.py` - transcribe a single audio file, optionally with the adapter
  - `common.py` - model, processor, dataset and padding helpers shared by the scripts
  - `text_norm.py` - Amharic text normalisation applied before scoring
  - `test.py` - the original quick test with Whisper medium
- `Frontend/` - Web interface (static page)
- `notebooks/kaggle_whisper_small_lora_amharic.ipynb` - runs the whole experiment on a Kaggle T4

## Running the experiment on Kaggle

Open the notebook in Kaggle, turn on **GPU T4** and **Internet**, and run all
cells. It measures the baseline, trains the adapter and measures again on the
same test split. The adapter is small because only the LoRA weights are saved.

To run the steps yourself on any CUDA machine:

```bash
pip install -r Backend/requirements.txt
python Backend/evaluate_wer.py --out results/baseline.json
python Backend/finetune.py --output_dir runs/whisper-small-am-lora
python Backend/evaluate_wer.py --adapter runs/whisper-small-am-lora/adapter --out results/lora.json
```

Useful flags: `--max_samples 50` on `evaluate_wer.py` for a quick check,
`--max_train_samples` on `finetune.py` for a short trial run.

## How the score is computed

Both the reference and the model output are normalised the same way before
`jiwer` compares them: Unicode NFC, Ethiopic and ASCII punctuation removed
(`። ፣ ፤ ፥ ፦ ፧` and the rest), whitespace collapsed.

Each result file has two scores:

- `plain` - the normalised text as written.
- `homophones_folded` - the same, but letters that sound alike in modern
  Amharic (ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ) are merged first. The gap between the two
  shows how much of the error is spelling choice rather than mishearing.

Character error rate (CER) is reported too, because Amharic words are long and
one wrong letter makes the whole word count as wrong in WER.

## Results

Not measured yet. Fill in from `results/baseline.json` and `results/lora.json`
after a Kaggle run.

| Model | WER | CER | WER (homophones folded) |
|---|---|---|---|
| whisper-small (base) | | | |
| whisper-small + LoRA | | | |

## Using the output in a larger pipeline

`transcribe.py --json` prints `{"audio": ..., "text": ...}`, so the
transcript can be passed straight to a next step, for example sign extraction
for an IMCI decision (voice -> transcript -> signs -> classification).

```bash
python Backend/transcribe.py Sound.wav --adapter runs/whisper-small-am-lora/adapter --json
```

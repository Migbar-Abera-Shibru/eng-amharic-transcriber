# ENG-AMHARIC TRANSCRIBER

Turns Amharic or English voice notes, recordings and videos into text. Every line has a time, and tapping it plays that moment.

- `Backend/`: the API, the speech models and the accuracy script
- `Frontend/`: the web page

## Run it

You need Python 3.10 to 3.12.

1. **Install ffmpeg:** `sudo apt install ffmpeg` (Linux), `brew install ffmpeg` (Mac) or `winget install ffmpeg` (Windows).

2. **Install the Python packages:**

   ```bash
   cd Backend
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install torch --index-url https://download.pytorch.org/whl/cpu   # skip this line if you have an NVIDIA GPU
   pip install -r requirements.txt
   ```

   On Windows this skips `kenlm`, a language model that reduces Amharic mistakes, because it needs a C++ compiler. The app works without it. To add it, install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with "Desktop development with C++", then run `pip install pyctcdecode kenlm`.

3. **Get the Amharic model (free, one time):** sign in to Hugging Face, accept the terms on [SaarAI/Amharic-ASR-v1](https://huggingface.co/SaarAI/Amharic-ASR-v1), then run `hf auth login`.

4. **Start it:** `uvicorn app:app`, then open http://localhost:8000

The first transcription in each language downloads its model (about 2.4 GB for Amharic), so it is slow once.

## Models

| Language | Default | Notes |
|---|---|---|
| Amharic | [SaarAI/Amharic-ASR-v1](https://huggingface.co/SaarAI/Amharic-ASR-v1) (CC-BY-4.0) | Runs on your computer. No punctuation, and numbers are written as words. |
| English | Whisper `small`, through faster-whisper | Runs on your computer. |
| Both | ElevenLabs (optional, paid) | Set `ENGINE` and `ELEVENLABS_API_KEY` in `Backend/.env`. Recordings are sent to ElevenLabs. |

Copy `Backend/.env.example` to `Backend/.env` to change settings.

## Measure accuracy

Put recordings in `Backend/samples/`, each with a text file of what was really said (`note1.ogg` and `note1.txt`). Write numbers as words. Then:

```bash
python evaluate.py samples --language am --engines local elevenlabs
```

It prints the share of wrong words and letters for each engine, and saves every clip side by side in `results.csv`.

## Test

```bash
pip install pytest
python -m pytest
```

The tests don't download any model.

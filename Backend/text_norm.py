"""Text normalisation used before scoring Amharic ASR output.

WER is very sensitive to punctuation and spacing, so both the reference and
the model output go through the same function before jiwer compares them.
"""
import re
import unicodedata

# Ethiopic punctuation: word space, full stop, comma, semicolon, colon,
# preface colon, question mark, paragraph separator.
_ETHIOPIC_PUNCT = "\u1360\u1361\u1362\u1363\u1364\u1365\u1366\u1367\u1368"
_PUNCT_RE = re.compile(r"[\u1360-\u1368!-/:-@\[-`{-~«»“”‘’…–—]")
_SPACE_RE = re.compile(r"\s+")

# Optional: letters that sound the same in modern Amharic and are often
# written interchangeably. Off by default so the score stays comparable with
# other FLEURS results; turn on to see how much of the error is spelling.
_HOMOPHONE_BASES = {
    "ሐ": "ሀ", "ኀ": "ሀ", "ሠ": "ሰ", "ዐ": "አ", "ፀ": "ጸ",
}


def _fold_homophones(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0x1200 <= code <= 0x137F:
            base = chr(code - (code - 0x1200) % 8)  # first form of the 8-letter row
            if base in _HOMOPHONE_BASES:
                order = (code - 0x1200) % 8
                ch = chr(ord(_HOMOPHONE_BASES[base]) + order)
        out.append(ch)
    return "".join(out)


def normalize_amharic(text: str, fold_homophones: bool = False) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = _PUNCT_RE.sub(" ", text)
    if fold_homophones:
        text = _fold_homophones(text)
    return _SPACE_RE.sub(" ", text).strip().lower()

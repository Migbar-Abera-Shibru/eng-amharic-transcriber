"""Amharic text helpers used by the accuracy script."""
import re
import unicodedata

# Letters that sound the same in Amharic. Each row is 7 vowel forms, mapped onto the last row.
SAME_SOUND = [("ሐሑሒሓሔሕሖ", "ሀሁሂሃሄህሆ"), ("ኀኁኂኃኄኅኆ", "ሀሁሂሃሄህሆ"),
              ("ሠሡሢሣሤሥሦ", "ሰሱሲሳሴስሶ"), ("ዐዑዒዓዔዕዖ", "አኡኢኣኤእኦ"), ("ፀፁፂፃፄፅፆ", "ጸጹጺጻጼጽጾ")]
LETTERS = str.maketrans({a: b for old, new in SAME_SOUND for a, b in zip(old, new)})
FIRST_FORM = str.maketrans("ሃኣ", "ሀአ")  # ሀ/ሃ and አ/ኣ are also said the same


def normalize(text):
    """One spelling per sound, no punctuation, single spaces."""
    text = unicodedata.normalize("NFC", text).lower().translate(LETTERS).translate(FIRST_FORM)
    text = re.sub(r"['’]", "", text)
    return re.sub(r"[\W_፡-፨]+", " ", text).strip()

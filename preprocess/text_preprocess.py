import re
import string

def clean_text(text: str) -> str:
    """
    Preprocess text for healthcare industry use cases.
    - Lowercase
    - Remove special chars, extra spaces
    - Expand common medical abbreviations
    - Normalize numbers and units
    """
    # Lowercase
    text = text.lower()

    # Remove unwanted characters but keep medical symbols (%, mg, ml, °c etc.)
    text = re.sub(r"[^a-z0-9\s\.\,\%\-\+\(\)\/°]", " ", text)

    # Remove multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Expand common medical abbreviations
    med_abbr = {
        "bp": "blood pressure",
        "hr": "heart rate",
        "ecg": "electrocardiogram",
        "hiv": "human immunodeficiency virus",
        "covid": "coronavirus disease",
        "dm": "diabetes mellitus"
    }
    for abbr, full in med_abbr.items():
        text = re.sub(rf"\b{abbr}\b", full, text)

    return text

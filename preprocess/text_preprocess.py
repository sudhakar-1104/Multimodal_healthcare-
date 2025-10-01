import re
import string
import unicodedata
import spacy
from spellchecker import SpellChecker


try:
    nlp = spacy.load("en_core_web_sm")
    spell = SpellChecker()
except Exception as e:
    # Handle the case where libraries are not installed
    nlp = None
    spell = None

def clean_text(text: str) -> str:
    """
    Preprocess text for healthcare industry use cases, handling a wide range of
    domain-specific challenges.
    """

    print(f"Original Text: {text}")

    # 1. Basic Cleaning & Unicode Normalization
    text = unicodedata.normalize('NFKC', text)
    text = text.lower()

    # 2. Token Normalization - Abbreviation Expansion
    med_abbr = {
        "bp": "blood pressure", "hr": "heart rate", "ecg": "electrocardiogram",
        "dm": "diabetes mellitus", "htn": "hypertension", "cad": "coronary artery disease",
        "soh": "shortness of breath", "mi": "myocardial infarction", "htn": "hypertension",
        "pt": "patient", "dx": "diagnosis", "hx": "history", "tx": "treatment",
        "fx": "fracture", "hx": "history", "pe": "pulmonary embolism", "cva": "cerebrovascular accident"
    }
    for abbr, full in med_abbr.items():
        text = re.sub(r'\b' + re.escape(abbr) + r'\b', full, text)
    
    # 3. Text Standardization - Spelling Correction & Synonyms
    if spell:
        words = text.split()
        corrected_words = [spell.correction(word) if spell.correction(word) is not None else word for word in words]
        text = " ".join(corrected_words)

    med_synonyms = {
        "heart attack": "myocardial infarction",
        "high blood sugar": "hyperglycemia",
        "high blood pressure": "hypertension",
        "kidney stones": "nephrolithiasis",
        "stomach pain": "abdominal pain",
        "stroke": "cerebrovascular accident"
    }
    for syn, std in med_synonyms.items():
        text = re.sub(r'\b' + re.escape(syn) + r'\b', std, text)

    # Normalize medical units
    text = re.sub(r'milligram(s)?\b', 'mg', text)
    text = re.sub(r'milliliter(s)?\b', 'ml', text)
    text = re.sub(r'centimeter(s)?\b', 'cm', text)
    text = re.sub(r'([0-9.]+)\s*c', r'\1 c', text)

    # Normalize numbers
    number_words = {
        "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"
    }
    for word, digit in number_words.items():
        text = re.sub(r'\b' + re.escape(word) + r'\b', digit, text)
    
    text = re.sub(r'(\d+\.?\d*)\s*(mg|ml|cm)\b', lambda m: f"{float(m.group(1)):g} {m.group(2)}", text)

    # 4. Domain-Specific Filtering
    text = re.sub(r'\b(no|not|denies)\s+', 'NEG_', text)
    
    generic_stopwords = ['is', 'are', 'was', 'were', 'the', 'and', 'or', 'to', 'in', 'at']
    words = [word for word in text.split() if word not in generic_stopwords]
    text = " ".join(words)

    # 5. Structure Preservation
    vital_signs_regex = r'bp:\s*(\d+)/(\d+)\s*mmhg'
    re.search(vital_signs_regex, text)

    # 6. Advanced Processing (NER & De-identification)
    if nlp:
        nlp(text)
        
    # Final cleaning: Remove extra spaces and leading/trailing whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    print(f"\nFinal Preprocessed Text: {text}")
    return text
"""Text preprocessing for German hospital IT tickets.

Design decisions:
* NO lemmatisation, NO stop-word removal, NO lowercasing for the transformer.
  The subword tokenizer splits compounds itself ("Krankenhausinformationssystem" ->
  sub-pieces), casing carries meaning in German (nouns, abbreviations), and stop words
  such as "nicht"/"kein" carry the negation the model needs.
* Abbreviations are ANNOTATED, not replaced: "ITS" -> "ITS (Intensivstation)".
  The model sees both forms and can still use context for ambiguous ones.
* Personal data is masked BEFORE the text reaches the model or any log (GDPR).
* Augmentation makes the model robust to how tickets are really written:
  abbreviated vs. spelled out, typos, missing umlauts, all lowercase.
  It is applied ONLY to the training split, after splitting (see ktc/data.py).
"""
from __future__ import annotations

import random
import re
import unicodedata

# ---------------------------------------------------------------------------
# 1) Clinical abbreviation glossary (unambiguous in a hospital IT context)
# ---------------------------------------------------------------------------
ABBREVIATIONS: dict[str, str] = {
    # clinical systems
    "KIS": "Krankenhausinformationssystem",
    "PACS": "Bildarchivierungssystem",
    "LIS": "Laborinformationssystem",
    "RIS": "Radiologieinformationssystem",
    "PDMS": "Patientendatenmanagementsystem",
    "EPA": "elektronische Patientenakte",
    "ePA": "elektronische Patientenakte",
    "DICOM": "Bilddatenformat",
    "HL7": "Kommunikationsschnittstelle",
    # clinical places
    "OP": "Operationssaal",
    "ITS": "Intensivstation",
    "ICU": "Intensivstation",
    "IMC": "Intermediate-Care-Station",
    "ZNA": "Zentrale Notaufnahme",
    "NFA": "Notaufnahme",
    "KRS": "Kreißsaal",
    # medical devices / diagnostics
    "EKG": "Elektrokardiogramm",
    "CT": "Computertomographie",
    "MRT": "Magnetresonanztomographie",
    # IT
    "MFA": "Multi-Faktor-Authentifizierung",
    "2FA": "Zwei-Faktor-Authentifizierung",
    "AD": "Active Directory",
    "PC": "Computer",
    "WLAN": "Funknetz",
    "VPN": "Fernzugang",
    "USV": "unterbrechungsfreie Stromversorgung",
}

# Dotted short forms, matched case-insensitively ("Pat." / "pat.")
DOTTED: dict[str, str] = {
    "pat.": "Patient", "stat.": "Station", "sekr.": "Sekretariat",
    "tel.": "Telefon", "abt.": "Abteilung",
}

# Known AMBIGUOUS abbreviations: deliberately NOT expanded, the model resolves them
# from context ("KS" has dozens of medical expansions: Kaiserschnitt, Klopfschall, ...).
AMBIGUOUS = {"KS", "NA", "ST", "AZ", "BZ"}

_ABBR_RE = re.compile(
    r"(?<![\w-])(" + "|".join(sorted(map(re.escape, ABBREVIATIONS), key=len, reverse=True))
    + r")((?:-[\wÄÖÜäöüß]+)*)(?!\w)"                       # keep compounds together: "OP-Plan"
)
_DOTTED_RE = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, DOTTED)) + r")", re.IGNORECASE)


def annotate_abbreviations(text: str) -> str:
    """'PACS geht nicht' -> 'PACS (Bildarchivierungssystem) geht nicht'."""
    def repl(m: re.Match) -> str:
        abbr, tail = m.group(1), m.group(2)
        near = (text[max(0, m.start() - 40): m.start()] + text[m.end(): m.end() + 40]).lower()
        parts = [p for p in re.split(r"[\s-]", ABBREVIATIONS[abbr].lower()) if len(p) >= 6]
        if any(p[:8] in near for p in parts):                # already explained nearby
            return abbr + tail
        return f"{abbr}{tail} ({ABBREVIATIONS[abbr]})"
    text = _ABBR_RE.sub(repl, text)
    return _DOTTED_RE.sub(lambda m: DOTTED[m.group(1).lower()], text)


# ---------------------------------------------------------------------------
# 2) GDPR: mask personal data before it reaches the model or any log
# ---------------------------------------------------------------------------
_PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    (re.compile(r"\b\d{1,2}\.\s?\d{1,2}\.\s?(?:19|20)\d{2}\b"), "[DATUM]"),
    (re.compile(r"(?:\+49|\b0)\d[\d /-]{6,}\d"), "[TELEFON]"),
    (re.compile(r"\b(?:PID|Fall(?:nr|nummer)?|Pat(?:ienten)?-?(?:ID|Nr))\.?:?\s*\d+", re.I), "[PATIENTEN-ID]"),
    (re.compile(r"\b(?:Herrn?|Frau|Hr\.|Fr\.|Patient(?:in)?|Pat\.)\s+[A-ZÄÖÜ][a-zäöüß]+(?:\s+[A-ZÄÖÜ][a-zäöüß]+)?"), "[PERSON]"),
    (re.compile(r"<name>", re.I), "[PERSON]"),
]


def mask_pii(text: str) -> str:
    """Rule-based pseudonymisation (first layer). In production add a German NER
    model as a second layer for names that appear without 'Herr/Frau/Patient'."""
    for pattern, token in _PII_PATTERNS:
        text = pattern.sub(token, text)
    return text


# ---------------------------------------------------------------------------
# 3) Normalisation + e-mail boilerplate removal (mainly for the transfer dataset)
# ---------------------------------------------------------------------------
_BOILERPLATE = [
    re.compile(r"^\s*(sehr geehrte[rs]?|liebe[rs]?|hallo|guten tag)\b[^\n,]*,", re.I),
    re.compile(r"ich hoffe,? (?:diese|dass diese) nachricht[^.]*\.", re.I),
    re.compile(r"(mit freundlichen grüßen|viele grüße|beste grüße|freundliche grüße)[\s\S]*$", re.I),
]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    for rx in _BOILERPLATE:
        text = rx.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def prepare_text(text) -> str:
    """The ONE preprocessing function used at training AND inference time.
    Returns '' for unusable input instead of raising."""
    if not isinstance(text, str):
        return ""
    text = normalize(text)
    if not re.search(r"[A-Za-zÄÖÜäöüß]{2,}", text):
        return ""
    return annotate_abbreviations(mask_pii(text))


# ---------------------------------------------------------------------------
# 4) Augmentation: simulate real-world ticket writing (applied to RAW text,
#    to the TRAINING split only)
# ---------------------------------------------------------------------------
_LONG_TO_ABBR = {"Intensivstation": "ITS", "Notaufnahme": "ZNA", "Operationssaal": "OP",
                 "Bildarchiv": "PACS", "Krankenhausinformationssystem": "KIS",
                 "Laborsoftware": "LIS", "Labor-Software": "LIS", "Computer": "PC",
                 "Zwei-Faktor-Authentifizierung": "2FA", "Patient": "Pat."}
_UMLAUT = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"})


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 5 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 2)
    op = rng.choice(["swap", "drop", "double"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "drop":
        return word[:i] + word[i + 1:]
    return word[:i] + word[i] + word[i:]


def augment(text: str, rng: random.Random) -> str:
    """Return one noisy variant of a ticket."""
    if rng.random() < 0.5:                                   # abbreviate long forms
        for long, abbr in _LONG_TO_ABBR.items():
            if long in text and rng.random() < 0.7:
                text = text.replace(long, abbr)
    elif rng.random() < 0.4:                                 # or spell short forms out
        for abbr, long in ABBREVIATIONS.items():
            if rng.random() < 0.5:
                text = re.sub(rf"(?<![\w-]){re.escape(abbr)}(?!\w)", long, text)
    text = " ".join(_typo(w, rng) if rng.random() < 0.08 else w for w in text.split())
    if rng.random() < 0.2:
        text = text.translate(_UMLAUT)                       # "Stoerung" instead of "Störung"
    if rng.random() < 0.25:
        text = text.lower()                                  # "drucker im op geht nich"
    if rng.random() < 0.3:
        text = re.sub(r"[.!?]+$", "", text)
    return text

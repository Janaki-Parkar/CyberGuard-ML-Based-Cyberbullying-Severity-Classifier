import re

MASKED_FORMS = {
    "f**k": "fuck",
    "f*ck": "fuck",
    "fu*k": "fuck",
    "fuk": "fuck",
    "k*ll": "kill",
    "k!ll": "kill",
    "k1ll": "kill",
    "r*pe": "rape",
    "r@pe": "rape",
    "m*lest": "molest",
    "k*dn*p": "kidnap",
    "sh*t": "shit",
}

def normalize_text(text: str) -> str:
    text = text.lower()
    for masked, plain in MASKED_FORMS.items():
        text = text.replace(masked, plain)

    text = text.translate(str.maketrans({"@": "a", "$": "s", "0": "o", "1": "i", "!": "i"}))
    text = re.sub(r"(?<=[a-z])[*._-]+(?=[a-z])", "", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    return text

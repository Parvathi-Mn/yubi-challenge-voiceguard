"""Voice-ASR-aware canonicalizer, homoglyph folder, and spoken-number parser."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Zero-width & bidirectional control characters commonly abused for obfuscation
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\xad]")

# Cross-script homoglyphs (Cyrillic, Greek, Math/Fullwidth -> ASCII)
_HOMOGLYPH_MAP = str.maketrans(
    {
        "\u0430": "a", "\u0410": "A",
        "\u0432": "b", "\u0412": "B",
        "\u0441": "c", "\u0421": "C",
        "\u0435": "e", "\u0415": "E",
        "\u0456": "i", "\u0406": "I",
        "\u0458": "j", "\u0408": "J",
        "\u043a": "k", "\u041a": "K",
        "\u043c": "m", "\u041c": "M",
        "\u043d": "h", "\u041d": "H",
        "\u043e": "o", "\u041e": "O",
        "\u0440": "p", "\u0420": "P",
        "\u0455": "s", "\u0405": "S",
        "\u0442": "t", "\u0422": "T",
        "\u0443": "y", "\u0423": "Y",
        "\u0445": "x", "\u0425": "X",
        "\u03b1": "a", "\u03b2": "b", "\u03b5": "e", "\u03bf": "o", "\u03c1": "p",
        "\u0131": "i", "\u0130": "I",
    }
)

_DIGIT_WORDS = {
    "zero": "0", "naught": "0", "nil": "0",
    "one": "1", "won": "1",
    "two": "2", "too": "2",
    "three": "3", "tree": "3",
    "four": "4", "for": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8", "ate": "8",
    "nine": "9", "niner": "9",
}
_STRICT_DIGIT_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "niner": "9",
}
_MULTIPLIERS = {"double": 2, "triple": 3, "quad": 4, "quadruple": 4}

_ONES_NUMBER = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS_NUMBER = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_CURRENCY_NUM_RE = re.compile(
    r"(?:\$|usd\s*|dollars?\s*)(\d+(?:,\d{3})*(?:\.\d{1,2})?)|(\d+(?:,\d{3})*(?:\.\d{1,2})?)\s*(?:dollars?|bucks|usd)",
    re.IGNORECASE,
)
_PERCENT_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent|pct)", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9']+|[.,!?;:\-]")
_DIGIT_RUN_RE = re.compile(r"\d+")
_ALPHA_NUM_RE = re.compile(r"[a-z]+|\d+")
_SPOKEN_UNIT_HINTS = ("dollar", "buck", "usd", "percent", "pct")


@dataclass(slots=True)
class NormalizedTurn:
    canonical_text: str
    digit_stream: str
    monetary_amounts_usd: list[float]
    percentages: list[float]


def _canonicalize_unicode(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    no_marks = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    nfkc = unicodedata.normalize("NFKC", no_marks)
    no_invis = _INVISIBLE_RE.sub("", nfkc)
    folded = no_invis.translate(_HOMOGLYPH_MAP)
    return " ".join(folded.split())


def _is_digit_token(tok: str) -> bool:
    return tok.isdigit() or tok in _STRICT_DIGIT_WORDS or tok == "oh" or tok in _MULTIPLIERS


def extract_spoken_digit_stream(canonical_lower: str) -> str:
    """Convert ASR spoken digit runs (including 'double five', 'oh', comma/hyphen splits) into digits."""
    # Collapse intra-sequence commas/hyphens so "four, five, three, two" keeps adjacency
    tokens = [t for t in _TOKEN_RE.findall(canonical_lower) if t not in (",", "-")]
    out_digits: list[str] = []
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if tok.isdigit():
            out_digits.append(tok)
            i += 1
            continue

        # Handle "double <digit>" / "triple <digit>"
        if tok in _MULTIPLIERS and i + 1 < n:
            nxt = tokens[i + 1]
            d = nxt if (nxt.isdigit() and len(nxt) == 1) else _STRICT_DIGIT_WORDS.get(nxt)
            if d is None and nxt == "oh":
                d = "0"
            if d is not None:
                out_digits.append(d * _MULTIPLIERS[tok])
                i += 2
                continue

        # Handle strict digit words when part of >=2 digit run or next to a digit/multiplier
        prev_is_digit = i > 0 and _is_digit_token(tokens[i - 1])
        next_is_digit = i + 1 < n and _is_digit_token(tokens[i + 1])

        if tok in _STRICT_DIGIT_WORDS and (prev_is_digit or next_is_digit):
            out_digits.append(_STRICT_DIGIT_WORDS[tok])
        elif tok == "oh" and (prev_is_digit or next_is_digit):
            out_digits.append("0")
        elif tok in _DIGIT_WORDS and prev_is_digit and next_is_digit:
            # Homophones like 'for'/'to'/'ate' only convert when sandwiched by digits
            out_digits.append(_DIGIT_WORDS[tok])
        i += 1

    return "".join(out_digits)


def _parse_spoken_number_phrase(words: list[str]) -> float | None:
    """Parse English cardinal/decimal phrase like 'three hundred fifty' or 'two point five'."""
    if not words:
        return None
    if "point" in words:
        p_idx = words.index("point")
        int_words = words[:p_idx]
        frac_words = words[p_idx + 1 :]
        if not frac_words:
            return None
        int_val = 0.0 if not int_words else _parse_spoken_number_phrase(int_words)
        if int_val is None:
            return None
        frac_digits: list[str] = []
        for fw in frac_words:
            if fw in _STRICT_DIGIT_WORDS:
                frac_digits.append(_STRICT_DIGIT_WORDS[fw])
            elif fw == "oh":
                frac_digits.append("0")
            elif fw.isdigit():
                frac_digits.append(fw)
            else:
                break
        if not frac_digits:
            return None
        return float(f"{int(int_val)}.{''.join(frac_digits)}")

    total = 0
    current = 0
    consumed = False
    for w in words:
        if w in _ONES_NUMBER:
            current += _ONES_NUMBER[w]
            consumed = True
        elif w in _TENS_NUMBER:
            current += _TENS_NUMBER[w]
            consumed = True
        elif w == "hundred":
            current = max(current, 1) * 100
            consumed = True
        elif w == "thousand":
            total += max(current, 1) * 1000
            current = 0
            consumed = True
        elif w == "and":
            continue
        else:
            break
    if not consumed:
        return None
    return float(total + current)


def extract_monetary_and_percent(canonical_lower: str) -> tuple[list[float], list[float]]:
    """Extract numeric and spoken-word USD amounts and percentages."""
    amounts: list[float] = []
    percents: list[float] = []

    for m in _CURRENCY_NUM_RE.finditer(canonical_lower):
        raw = m.group(1) or m.group(2)
        if raw:
            try:
                amounts.append(float(raw.replace(",", "")))
            except ValueError:
                pass

    for m in _PERCENT_NUM_RE.finditer(canonical_lower):
        try:
            percents.append(float(m.group(1)))
        except ValueError:
            pass

    # Spoken currency / percent phrases (fast guard skips tokenization on 95%+ turns)
    if any(hint in canonical_lower for hint in _SPOKEN_UNIT_HINTS):
        tokens = _ALPHA_NUM_RE.findall(canonical_lower)
        num_vocab = set(_ONES_NUMBER) | set(_TENS_NUMBER) | {"hundred", "thousand", "and", "point", "oh"}
        i = 0
        while i < len(tokens):
            if tokens[i] in num_vocab and tokens[i] not in {"and", "point"}:
                j = i
                while j < len(tokens) and tokens[j] in num_vocab:
                    j += 1
                if j < len(tokens) and tokens[j] in {"dollars", "dollar", "bucks", "usd"}:
                    val = _parse_spoken_number_phrase(tokens[i:j])
                    if val is not None:
                        amounts.append(val)
                elif j < len(tokens) and tokens[j] in {"percent", "pct"}:
                    val = _parse_spoken_number_phrase(tokens[i:j])
                    if val is not None:
                        percents.append(val)
                i = j + 1
            else:
                i += 1

    return amounts, percents


def normalize_turn(text: str) -> NormalizedTurn:
    """Produce canonical lowercase text, ASR digit stream, and extracted quantities."""
    canonical = _canonicalize_unicode(text)
    lower = canonical.lower()
    digit_stream = extract_spoken_digit_stream(lower)
    amounts, percents = extract_monetary_and_percent(lower)
    return NormalizedTurn(
        canonical_text=canonical,
        digit_stream=digit_stream,
        monetary_amounts_usd=amounts,
        percentages=percents,
    )

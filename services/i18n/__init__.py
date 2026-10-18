"""Language capabilities shared with the browser extension.

Script detection is deliberately coarse: several languages share a script.
An explicit user selection always wins. No text is translated by this module.
"""

from __future__ import annotations

import json
import re
from importlib.resources import files


def languages() -> list[dict]:
    return json.loads(files(__package__).joinpath("languages.json").read_text(encoding="utf-8"))


LANGUAGES = {entry["code"]: entry for entry in languages()}


def resolve_language(text: str, requested: str = "auto") -> str:
    if requested != "auto":
        if requested not in LANGUAGES:
            raise ValueError(f"unsupported language: {requested}")
        return requested
    # Script defaults, not a claim to distinguish Hindi/Marathi or Bengali/Assamese.
    scripts = [
        ("\u0980", "\u09ff", "bn"),
        ("\u0a00", "\u0a7f", "pa"),
        ("\u0a80", "\u0aff", "gu"),
        ("\u0b00", "\u0b7f", "or"),
        ("\u0b80", "\u0bff", "ta"),
        ("\u0c00", "\u0c7f", "te"),
        ("\u0c80", "\u0cff", "kn"),
        ("\u0d00", "\u0d7f", "ml"),
        ("\u1c50", "\u1c7f", "sat"),
        ("\uabc0", "\uabff", "mni"),
        ("\u0600", "\u06ff", "ur"),
        ("\u0900", "\u097f", "hi"),
    ]
    counts = [(sum(lo <= c <= hi for c in text), code) for lo, hi, code in scripts]
    count, code = max(counts, default=(0, "en"))
    if count:
        return code
    if re.search(r"\b(?:hai|hain|nahi|nahin|kya|sach|jhuth|khabar)\b", text, re.I):
        return "hi-Latn"
    return "en"

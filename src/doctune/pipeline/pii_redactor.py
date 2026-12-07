"""
pipeline/pii_redactor.py
-------------------------
Enterprise PII Redaction and Anonymization Module.
Provides dual-engine protection:
  1. Microsoft Presidio Analyzer + Anonymizer (when installed)
  2. High-speed compiled regex & pattern fallback (zero external dependencies)
Protects private documents from leaking names, emails, phone numbers,
government IDs, financial data, and credentials during synthetic QA and LLM training.
"""

import hashlib
import hmac
import os
import re
import secrets
from typing import Any, Dict, List, Optional, Tuple

# Try importing Microsoft Presidio
HAS_PRESIDIO = False
try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine
    _analyzer = AnalyzerEngine()
    _anonymizer = AnonymizerEngine()
    HAS_PRESIDIO = True
except Exception:
    _analyzer = None
    _anonymizer = None
    HAS_PRESIDIO = False

# Module-level process salt fallback when DOCTUNE_PII_SALT is not configured
_DEFAULT_PII_SALT = os.environ.get("DOCTUNE_PII_SALT") or secrets.token_hex(16)

# Supported default entities
ALL_ENTITIES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "US_SSN",
    "CREDIT_CARD",
    "IP_ADDRESS",
    "API_KEY",
]


def luhn_check(card_number: str) -> bool:
    """Validate a candidate payment card number using the Luhn algorithm."""
    digits = re.sub(r"[\s-]", "", card_number)
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return (total % 10) == 0


# Comprehensive Regex Patterns for fallback & credential scrubbing
REGEX_PATTERNS = {
    "EMAIL_ADDRESS": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),
    # Requires explicit area code + separator/parentheses with word boundaries to avoid matching bare IDs/dates
    "PHONE_NUMBER": re.compile(
        r"(?<!\w)(?:\+?1[\s.-]?)?(?:\([2-9]\d{2}\)[\s.-]?|[2-9]\d{2}[\s.-])[2-9]\d{2}[\s.-]\d{4}(?:\s*(?:#|x\.?|ext\.?|extension)\s*\d+)?(?!\w)"
    ),
    "US_SSN": re.compile(
        r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b"
    ),
    # Matches 13-19 digit card numbers with optional spaces or hyphens; verified via Luhn in analyze()
    "CREDIT_CARD": re.compile(
        r"(?<!\d)(?:4\d{3}|5[1-5]\d{2}|2(?:22[1-9]|2[3-9]\d|[3-6]\d{2}|7[01]\d|720)|6(?:011|5\d{2})|3[47]\d{2}|3(?:0[0-5]|[68]\d)\d)(?:[\s-]?\d){9,15}(?!\d)"
    ),
    "IP_ADDRESS": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b"
    ),
    "API_KEY": re.compile(
        r"\b(?:sk-[a-zA-Z0-9_-]{20,}|AKIA[0-9A-Z]{16}|ghp_[a-zA-Z0-9]{36}|xox[baprs]-[0-9a-zA-Z]{10,48}|ey[A-Za-z0-9_-]{15,}\.ey[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,})\b"
    ),
    # Case-sensitive proper name matching after honorific (case-insensitive honorific only)
    "PERSON": re.compile(
        r"\b(?i:Dr\.|Mr\.|Mrs\.|Ms\.|Prof\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"
    ),
}


class PIIRedactor:
    """
    Sanitizes enterprise documents to prevent memorization of PII during fine-tuning.
    """

    def __init__(
        self,
        entities: Optional[List[str]] = None,
        mode: str = "placeholder",
        custom_fillers: Optional[Dict[str, str]] = None,
        salt: Optional[str] = None,
    ):
        self.entities = set(entities or ALL_ENTITIES)
        mode_str = mode or "placeholder"
        if mode_str.lower().startswith("custom:"):
            self.mode = f"custom:{mode_str[7:].strip()}"
        else:
            self.mode = mode_str.lower()
        self.custom_fillers = custom_fillers or {}
        self.salt = salt if salt is not None else (os.environ.get("DOCTUNE_PII_SALT") or _DEFAULT_PII_SALT)
        self.has_presidio = HAS_PRESIDIO

    def analyze(self, text: str) -> List[Dict[str, Any]]:
        """Identify sensitive PII locations, values, and entity types."""
        results: List[Dict[str, Any]] = []

        # 1. Run Presidio if available
        if self.has_presidio and _analyzer:
            try:
                presidio_entities = [
                    e for e in self.entities
                    if e in ("PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "US_SSN", "CREDIT_CARD", "IP_ADDRESS")
                ]
                if presidio_entities:
                    p_results = _analyzer.analyze(text=text, entities=presidio_entities, language="en")
                    for r in p_results:
                        matched = text[r.start:r.end]
                        if r.entity_type == "CREDIT_CARD" and not luhn_check(matched):
                            continue
                        results.append({
                            "entity": r.entity_type,
                            "start": r.start,
                            "end": r.end,
                            "score": r.score,
                            "text": matched,
                        })
            except Exception:
                pass

        # 2. Always run Regex supplement/fallback (overlap check deduplicates against Presidio)
        for entity_type, pattern in REGEX_PATTERNS.items():
            if entity_type not in self.entities:
                continue

            for match in pattern.finditer(text):
                m_start, m_end = match.start(), match.end()
                matched_text = match.group(0).strip()
                if not matched_text:
                    continue

                if entity_type == "CREDIT_CARD" and not luhn_check(matched_text):
                    continue

                # Avoid duplicate / overlapping spans
                if any(
                    r["start"] <= m_start < r["end"] or r["start"] < m_end <= r["end"]
                    or (m_start <= r["start"] and m_end >= r["end"])
                    for r in results
                ):
                    continue

                results.append({
                    "entity": entity_type,
                    "start": m_start,
                    "end": m_end,
                    "score": 0.95,
                    "text": matched_text,
                })

        # Sort matches by starting offset, preferring longer spans on tie
        results.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))

        # Guarantee strictly non-overlapping spans
        non_overlapping: List[Dict[str, Any]] = []
        last_end = -1
        for m in results:
            if m["start"] >= last_end:
                non_overlapping.append(m)
                last_end = m["end"]

        return non_overlapping

    def mask_value(self, entity_type: str, raw_val: str) -> str:
        """Produce a safe, partially-masked preview of a PII value (never returns raw PII)."""
        if "@" in raw_val:
            parts = raw_val.split("@", 1)
            user = parts[0]
            masked_user = (user[0] + "***") if len(user) > 1 else "***"
            return f"{masked_user}@{parts[1]}"
        if len(raw_val) > 4:
            return raw_val[:2] + ("*" * (len(raw_val) - 4)) + raw_val[-2:]
        return "*" * max(3, len(raw_val))

    def _format_replacement(self, entity_type: str, raw_val: str) -> str:
        """Format the anonymized token based on the selected mode or custom fillers."""
        if entity_type in self.custom_fillers:
            return self.custom_fillers[entity_type]

        if self.mode == "mask":
            return self.mask_value(entity_type, raw_val)

        elif self.mode == "synthetic_hash":
            h = hmac.new(
                self.salt.encode("utf-8"),
                raw_val.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()[:8]
            return f"[{entity_type}_{h}]"

        elif self.mode == "semantic_tag":
            tag_map = {
                "PERSON": "<NAME>",
                "PHONE_NUMBER": "<PHONE>",
                "EMAIL_ADDRESS": "<EMAIL>",
                "US_SSN": "<SSN>",
                "CREDIT_CARD": "<CREDIT_CARD>",
                "IP_ADDRESS": "<IP_ADDRESS>",
                "API_KEY": "<API_KEY>",
            }
            return tag_map.get(entity_type, f"<{entity_type}>")

        elif self.mode.startswith("custom:"):
            filler = self.mode.split("custom:", 1)[1].strip()
            if not filler:
                return f"[{entity_type}]"
            if (filler.startswith("[") and filler.endswith("]")) or (filler.startswith("<") and filler.endswith(">")):
                return filler
            return f"[{filler}]"

        # Default: placeholder ([EMAIL_ADDRESS], [PERSON], etc.)
        return f"[{entity_type}]"

    def redact(self, text: str) -> Tuple[str, Dict[str, int]]:
        """
        Scrub PII from text.
        Returns:
            Tuple of (anonymized_text, entity_counts_dict)
        """
        if not text:
            return "", {}

        matches = self.analyze(text)
        if not matches:
            return text, {}

        counts: Dict[str, int] = {}
        pieces = []
        last_idx = len(text)

        for match in reversed(matches):
            ent = match["entity"]
            start = match["start"]
            end = match["end"]
            raw_val = match["text"]

            replacement = self._format_replacement(ent, raw_val)
            pieces.append(text[end:last_idx])
            pieces.append(replacement)
            last_idx = start
            counts[ent] = counts.get(ent, 0) + 1

        pieces.append(text[:last_idx])
        pieces.reverse()
        anonymized_text = "".join(pieces)

        return anonymized_text, counts


# Global singleton instance for quick use
pii_redactor = PIIRedactor()

"""Detectors for secrets, PII, and blocked file paths (Phase 2).

PLAN section 9:
- secret detectors (API-key patterns, private keys, .env-style lines)
- PII detectors (emails, phone numbers including Indian formats, ID-number patterns)
- path rules from config (for example secrets/**, *.pem)
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Secrets detection
# ---------------------------------------------------------------------------

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("openai_api_key", re.compile(r"\b(?:sk-[a-zA-Z0-9_\-]{20,}|sk-proj-[a-zA-Z0-9_\-]{20,})\b")),
    ("anthropic_api_key", re.compile(r"\bsk-ant-[a-zA-Z0-9_\-]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{36,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("aws_secret_key", re.compile(r"(?i)\baws_secret_access_key\s*[:=]\s*['\"]?[A-Za-z0-9/+=]{40}['\"]?")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9a-zA-Z-]{10,}\b")),
    ("stripe_key", re.compile(r"\b(?:sk|pk)_(?:live|test)_[0-9a-zA-Z]{24,}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[a-zA-Z0-9_\-\.]{28,}\b")),
]

_ENV_SECRET_RE = re.compile(
    r"""(?i)\b(?:api[_-]?key|secret[_-]?key|auth[_-]?token|access[_-]?token|private[_-]?key|password|client[_-]?secret)\s*[:=]\s*(?:['"]([^'"]{8,})['"]|([A-Za-z0-9_\-\./+=@!#$%^&*~]{8,}))"""
)

_PLACEHOLDER_VALUES = {
    "your_key_here",
    "your_api_key",
    "placeholder",
    "xxx",
    "xxxx",
    "changeme",
    "password",
    "secret",
    "dummy",
    "example",
    "test",
    "null",
    "none",
    "true",
    "false",
    "todo",
}


def detect_secrets(text: str) -> list[str]:
    """Return reasons for any secrets detected in text."""
    reasons: list[str] = []
    if not text:
        return reasons

    # Quick pre-filter before regex matching
    has_secret_indicator = any(
        sub in text
        for sub in (
            "PRIVATE KEY",
            "sk-",
            "ghp_",
            "gho_",
            "ghu_",
            "ghs_",
            "ghr_",
            "AKIA",
            "xoxb-",
            "xoxa-",
            "xoxp-",
            "xoxr-",
            "sk_live_",
            "sk_test_",
            "Bearer ",
            "bearer ",
            "aws_secret",
            "api_key",
            "api-key",
            "secret_key",
            "secret-key",
            "auth_token",
            "access_token",
            "password",
            "client_secret",
        )
    )
    if not has_secret_indicator and "=" not in text and ":" not in text:
        return reasons

    if "PRIVATE KEY" in text and _SECRET_PATTERNS[0][1].search(text):
        reasons.append("detected secret (private_key)")
    if "sk-" in text:
        if _SECRET_PATTERNS[1][1].search(text):
            reasons.append("detected secret (openai_api_key)")
        if _SECRET_PATTERNS[2][1].search(text):
            reasons.append("detected secret (anthropic_api_key)")
    if "gh" in text and _SECRET_PATTERNS[3][1].search(text):
        reasons.append("detected secret (github_token)")
    if "AKIA" in text and _SECRET_PATTERNS[4][1].search(text):
        reasons.append("detected secret (aws_access_key)")
    if "aws" in text.lower() and _SECRET_PATTERNS[5][1].search(text):
        reasons.append("detected secret (aws_secret_key)")
    if "xox" in text and _SECRET_PATTERNS[6][1].search(text):
        reasons.append("detected secret (slack_token)")
    if ("sk_" in text or "pk_" in text) and _SECRET_PATTERNS[7][1].search(text):
        reasons.append("detected secret (stripe_key)")
    if "bearer" in text.lower() and _SECRET_PATTERNS[8][1].search(text):
        reasons.append("detected secret (bearer_token)")

    if "=" in text or ":" in text:
        for match in _ENV_SECRET_RE.finditer(text):
            val = (match.group(1) or match.group(2) or "").lower()
            if val not in _PLACEHOLDER_VALUES and not val.startswith("your_"):
                reasons.append("detected secret in assignment (.env pattern)")
                break

    return reasons


# ---------------------------------------------------------------------------
# PII detection
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,7}\b")

# Indian mobile numbers: 10 digits starting with 6,7,8,9; optional +91 or 0 prefix
_INDIAN_PHONE_RE = re.compile(r"(?:\+91[\-\s]?)?[6-9]\d{9}\b|\b0[6-9]\d{9}\b")

# US / International 10-digit phone: (XXX) XXX-XXXX or XXX-XXX-XXXX
_US_INTL_PHONE_RE = re.compile(r"(?:\+?1[\-\s]?)?(?:\(\d{3}\)|\b\d{3})[\-\s]?\d{3}[\-\s]?\d{4}\b")

# Indian PAN card: 5 uppercase letters, 4 digits, 1 uppercase letter
_INDIAN_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")

# Indian Aadhaar card: 12 digits, often in 4-digit groups
_INDIAN_AADHAAR_RE = re.compile(r"\b[2-9]\d{3}[\s\-]\d{4}[\s\-]\d{4}\b")

# US SSN: XXX-XX-XXXX
_US_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

# Credit card patterns (Visa, Mastercard, Amex, Discover or generic 16-digit chunked)
_CREDIT_CARD_RE = re.compile(
    r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b|\b(?:\d{4}[\-\s]){3}\d{4}\b"
)


def detect_pii(text: str) -> list[str]:
    """Return reasons for any PII detected in text."""
    reasons: list[str] = []
    if not text:
        return reasons

    # Quick pre-filter: emails require '@'
    if "@" in text and _EMAIL_RE.search(text):
        reasons.append("detected PII (email)")

    # All numeric ID & phone detectors require digits
    has_digits = any(c.isdigit() for c in text[:1000]) if len(text) > 1000 else any(c.isdigit() for c in text)
    if not has_digits and not any(c.isdigit() for c in text):
        return reasons

    if _INDIAN_PAN_RE.search(text):
        reasons.append("detected PII (Indian PAN)")

    if _INDIAN_AADHAAR_RE.search(text):
        reasons.append("detected PII (Indian Aadhaar)")

    if _US_SSN_RE.search(text):
        reasons.append("detected PII (US SSN)")

    if _CREDIT_CARD_RE.search(text):
        reasons.append("detected PII (credit card number)")

    if _INDIAN_PHONE_RE.search(text):
        reasons.append("detected PII (Indian phone number)")
    elif _US_INTL_PHONE_RE.search(text):
        reasons.append("detected PII (phone number)")

    return reasons


# ---------------------------------------------------------------------------
# Path rules detection
# ---------------------------------------------------------------------------

_PATH_REGEX_CACHE: dict[str, tuple[str, re.Pattern[str]]] = {}


def _get_path_pattern_check(pattern: str) -> tuple[str, re.Pattern[str]]:
    if pattern in _PATH_REGEX_CACHE:
        return _PATH_REGEX_CACHE[pattern]

    norm = pattern.replace("\\", "/")
    if norm.endswith("/**"):
        prefix = norm[:-3].rstrip("/")
        regex = re.compile(rf"(?i)(?:^|[\s'\"`(=])(?:(?:\./|/)?{re.escape(prefix)}/[^\s'\"`)]*)")
        check = (prefix, regex)
    elif norm.startswith("*."):
        ext = norm[1:]
        regex = re.compile(rf"(?i)(?:^|[\s'\"`(=])[^\s'\"`)]*{re.escape(ext)}\b")
        check = (ext, regex)
    elif "*id_rsa*" in norm or norm == "id_rsa*":
        regex = re.compile(r"(?i)(?:^|[\s'\"`(=])[^\s'\"`)]*id_rsa[^\s'\"`)]*")
        check = ("id_rsa", regex)
    else:
        escaped = re.escape(norm).replace(r"\*", r"[^\s'\"`)]*")
        sub = norm.replace("*", "")
        regex = re.compile(rf"(?i)(?:^|[\s'\"`(=])[^\s'\"`)]*{escaped}")
        check = (sub, regex)

    _PATH_REGEX_CACHE[pattern] = check
    return check


def detect_blocked_paths(text: str, blocked_patterns: list[str]) -> list[str]:
    """Return reasons for any blocked paths found in text."""
    if not text or not blocked_patterns:
        return []

    hits: list[str] = []
    text_lower = text.lower()
    for pattern in blocked_patterns:
        substr, reg = _get_path_pattern_check(pattern)
        if substr and substr.lower() not in text_lower:
            continue
        m = reg.search(text)
        if m:
            matched_str = m.group(0).strip(" '\"`(=/")
            hits.append(f"detected blocked path matching rule '{pattern}': {matched_str}")
            return hits
    return hits

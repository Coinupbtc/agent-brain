"""Secret redaction. Runs on every turn before it is stored, and on every page before it is written.

Precision matters as much as recall here: the episode store keeps the owner's exact words, so a pattern that
eats ordinary speech destroys memory. Each pattern can carry a validator that rejects look-alikes
(2026-11-02 audit: "like a secret <12 words>" in a voice note, "password: sudo", sha256 digests, Solana tx ids).
"""
from __future__ import annotations

import re
from typing import Callable


def _looks_secret(v: str) -> bool:
    """A value after `password:` etc. that is plausibly a secret, not prose or a command."""
    v = v.strip("`*_")
    if len(v) < 8 or v.startswith(("[REDACTED", "<", "$", "{", "(")):
        return False
    if v.lower() in {"required", "optional", "redacted", "changeme", "none", "null", "unset", "example"}:
        return False
    return bool(re.search(r"\d", v)) or len(v) >= 16 or (re.search(r"[a-z]", v) and re.search(r"[A-Z]", v))


def _not_after(*prefixes: str) -> Callable[[re.Match], bool]:
    """Reject a match whose preceding text ends with one of these (public ids, digests)."""
    def ok(m: re.Match) -> bool:
        before = m.string[max(0, m.start() - 16):m.start()].lower()
        return not any(before.endswith(p) for p in prefixes)
    return ok


# (name, pattern, group-to-redact or 0 for whole match, validator or None)
_PATTERNS: list[tuple[str, re.Pattern, int, Callable[[re.Match], bool] | None]] = [
    ("pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"), 0, None),
    ("anthropic", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}"), 0, None),
    ("openai", re.compile(r"\bsk-(?:proj-|or-v1-)?[A-Za-z0-9_\-]{20,}"), 0, None),
    ("github", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"), 0, None),
    ("slack", re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{10,}"), 0, None),
    ("telegram-bot", re.compile(r"\b\d{8,10}:[A-Za-z0-9_\-]{35}\b"), 0, None),
    ("aws", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), 0, None),
    ("google", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"), 0, None),
    ("huggingface", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"), 0, None),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"), 0, None),
    ("bearer", re.compile(r"(?i)\bbearer\s+([A-Za-z0-9._~+/\-]{20,}=*)"), 1, None),
    ("url-cred", re.compile(r"(?i)\b[a-z][a-z0-9+.\-]*://[^/\s:@]+:(?!\[REDACTED)([^/\s@]{3,})@"), 1, None),
    # hex private keys; a sha256 digest has the same shape, so labelled digests stay
    ("hex64", re.compile(r"\b(?:0x)?[a-fA-F0-9]{64}\b"), 0, _not_after("sha256:", "sha256 ", "sha256=", "digest:", "digest ")),
    # base58 Solana-style secret keys (87-88 chars); a transaction id in an explorer URL is public
    ("base58-key", re.compile(r"\b[1-9A-HJ-NP-Za-km-z]{86,90}\b"), 0, _not_after("/tx/", "/signature/")),
    # key = value style assignments, only when the value looks like a secret
    ("assign", re.compile(
        r"(?i)\b(?:api[_\-]?key|apikey|secret(?:[_\-]?key)?|access[_\-]?token|auth[_\-]?token|refresh[_\-]?token|"
        r"client[_\-]?secret|password|passwd|private[_\-]?key|priv[_\-]?key|passphrase|mnemonic|seed[_\-]?phrase)"
        r"\b[\"']?\s*[:=]\s*[\"']?(?!\[REDACTED)([^\s\"',;]{6,})"), 1, lambda m: _looks_secret(m.group(1))),
    # a seed phrase written out after an explicit label: 12-24 lowercase words
    ("seed-words", re.compile(
        r"(?i)\b(?:(?:seed|recovery|mnemonic|secret)\s+(?:phrase|words)|mnemonic)\s*[:=\-]?\s*"
        r"((?:[a-z]{3,8}[ \t]+){11,23}[a-z]{3,8})"), 1, None),
]


def redact(text: str) -> tuple[str, int]:
    """Return (redacted text, number of redactions)."""
    if not text:
        return text, 0
    n = 0
    for name, pat, grp, valid in _PATTERNS:
        def _sub(m: re.Match, name=name, grp=grp, valid=valid) -> str:
            nonlocal n
            if valid is not None and not valid(m):
                return m.group(0)
            n += 1
            if grp == 0:
                return f"[REDACTED:{name}]"
            s, e = m.span(grp)
            ms, _ = m.span(0)
            whole = m.group(0)
            return whole[: s - ms] + f"[REDACTED:{name}]" + whole[e - ms:]
        text = pat.sub(_sub, text)
    return text, n


def has_secret(text: str) -> list[str]:
    """Names of patterns that match (the last gate before writing pages)."""
    hits = []
    for name, pat, _, valid in _PATTERNS:
        for m in pat.finditer(text or ""):
            if valid is None or valid(m):
                hits.append(name)
                break
    return hits

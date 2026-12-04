"""Standalone Zero-PII & Scope-Hygiene verification gate for cellgemma-diagnostics.

Checks every file in the repository (plus PNG binary metadata chunks and .git/config if present):
1. Zero real PII: dynamically derives runtime OS username / home-dir / hostname tokens
   (never hardcodes any real personal name in source code), bans local OS paths,
   non-noreply emails, API tokens, IPv4 addresses, Kaggle kernel-metadata files,
   previous-repo references, and PNG text metadata chunks. Explicitly allows the
   confirmed pseudonymous publisher identity (`nminusonee` / `nminusonee@users.noreply.github.com`).
2. Zero therapeutic / immunology / drug-discovery claim framing across authored docs,
   scripts, and source modules while allowing factual dataset, cell-line, perturbation,
   and gene-probe nouns.
"""
from __future__ import annotations

import getpass
import os
import re
import socket
import struct
import sys
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_PSEUDONYM = "nminusonee"
ALLOWED_EMAILS = {"nminusonee@users.noreply.github.com"}

# Generic non-PII words that should never be flagged if they appear in a hostname/username
SAFE_RUNTIME_TOKENS = {
    ALLOWED_PSEUDONYM,
    "users",
    "user",
    "home",
    "admin",
    "administrator",
    "root",
    "local",
    "localhost",
    "desktop",
    "laptop",
    "windows",
    "system",
    "runner",
    "github",
    "work",
}

# Patterns constructed cleanly without embedding literal local paths
LOCAL_PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:[/\\]{1,2}Users[/\\]{1,2}[^\s\"'`]+", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9_])/Users/[A-Za-z0-9._ -]+"),
    re.compile(r"(?<![A-Za-z0-9_])/home/[A-Za-z0-9._-]+"),
    re.compile(r"cellgemma-" + r"research", re.IGNORECASE),
]

TOKEN_PATTERNS = [
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")

# Therapeutic / immunology / drug-discovery CLAIM FRAMING (constructed via tuples so
# the scanner source itself does not contain verbatim banned phrases).
BANNED_CLAIM_PARTS: list[tuple[str, ...]] = [
    ("tumor-immune", "sensitization"),
    ("therapeutic", "window"),
    ("therapeutic", "candidate"),
    ("drug", "discovery"),
    ("clinical", "translation"),
    ("anti-PD-L1", "blockade"),
    ("checkpoint", "blockade"),
    ("combination", "therapy"),
    ("synergistic", "therapy"),
    ("superstar", "drug"),
    ("safe", "for", "T", "cells"),
    ("spares", "T", "cells"),
    ("immune", "evasion"),
    ("sensitizes", "tumor"),
    ("lead", "compound"),
    ("promising", "candidate"),
    ("wet-lab", "validation"),
    ("Ebert", "et", "al"),
]

BANNED_CLAIM_REGEXES = [
    re.compile(r"\b" + r"\s+".join(re.escape(part) for part in parts) + r"\b", re.IGNORECASE)
    for parts in BANNED_CLAIM_PARTS
]

TEXT_EXTS = {
    ".py",
    ".md",
    ".txt",
    ".json",
    ".csv",
    ".toml",
    ".yml",
    ".yaml",
    ".cfg",
    ".ini",
    ".gitignore",
}

AUTHORED_SCOPE_DIRS = {"src", "scripts", "docs", "tests"}
AUTHORED_ROOT_FILES = {"README.md", "DIAGNOSTICS_REPORT.md", "pyproject.toml"}


def get_runtime_pii_tokens() -> list[str]:
    """Dynamically extract runtime OS identity tokens without hardcoding any real PII."""
    raw_sources = [
        getpass.getuser(),
        Path.home().name,
        socket.gethostname(),
    ]
    extra = os.environ.get("EXTRA_PII_TERMS", "")
    if extra:
        raw_sources.extend(extra.split(","))

    tokens: set[str] = set()
    for src in raw_sources:
        if not src:
            continue
        cleaned_full = src.strip()
        if len(cleaned_full) >= 4 and cleaned_full.lower() not in SAFE_RUNTIME_TOKENS:
            tokens.add(cleaned_full)
        for tok in re.split(r"[^A-Za-z0-9]+", cleaned_full):
            if len(tok) >= 4 and tok.lower() not in SAFE_RUNTIME_TOKENS:
                tokens.add(tok)
    return sorted(tokens)


def inspect_png_text_chunks(png_path: Path) -> list[str]:
    """Return any tEXt / iTXt / zTXt chunk types present in a PNG file."""
    data = png_path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return [f"invalid PNG header in {png_path.name}"]
    found: list[str] = []
    pos = 8
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        if ctype in (b"tEXt", b"iTXt", b"zTXt"):
            found.append(ctype.decode("ascii"))
        pos += 12 + length
    return found


def iter_repo_files(repo_root: Path) -> Iterable[Path]:
    for p in sorted(repo_root.rglob("*")):
        if not p.is_file():
            continue
        parts = set(p.relative_to(repo_root).parts)
        if ".git" in parts or "__pycache__" in parts or ".venv" in parts:
            continue
        yield p


def check_zero_pii(repo_root: Path = REPO_ROOT) -> list[str]:
    """Return list of all PII / metadata hygiene violations across the repository."""
    violations: list[str] = []
    runtime_tokens = get_runtime_pii_tokens()
    runtime_rxs = [re.compile(r"\b" + re.escape(tok) + r"\b", re.IGNORECASE) for tok in runtime_tokens]

    files_to_scan = list(iter_repo_files(repo_root))
    git_config = repo_root / ".git" / "config"
    if git_config.is_file():
        files_to_scan.append(git_config)

    for path in files_to_scan:
        rel = str(path.relative_to(repo_root))

        # 1. Ban Kaggle kernel-metadata files
        if path.name.lower() == "kernel-metadata.json":
            violations.append(f"[KAGGLE_META] Forbidden file: {rel}")
            continue

        # 2. Check PNG files for stray text metadata chunks
        if path.suffix.lower() == ".png":
            chunks = inspect_png_text_chunks(path)
            if chunks:
                violations.append(f"[PNG_META] {rel} contains text chunks: {chunks}")
            continue

        if path.suffix.lower() not in TEXT_EXTS and path.name not in {".gitignore", "config"}:
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        # Skip self-matching regex definition lines in check_hygiene.py
        is_self = path.resolve() == Path(__file__).resolve()

        # 3. Local filesystem paths & prior-repo references
        if not is_self:
            for rx in LOCAL_PATH_PATTERNS:
                m = rx.search(text)
                if m:
                    violations.append(f"[LOCAL_PATH] {rel}: matched {m.group(0)!r}")

        # 4. API keys / tokens
        if not is_self:
            for rx in TOKEN_PATTERNS:
                m = rx.search(text)
                if m:
                    violations.append(f"[SECRET_TOKEN] {rel}: matched secret pattern")

        # 5. Personal (non-noreply) email addresses
        for m in EMAIL_RE.finditer(text):
            email = m.group(0).lower()
            if email not in ALLOWED_EMAILS:
                violations.append(f"[EMAIL] {rel}: disallowed email {email!r}")

        # 6. IPv4 addresses (skip raw JSON floats/scientific strings only if clearly not IPv4;
        # JSON files don't have IPv4s, so check all text files)
        if not is_self and path.suffix.lower() != ".json":
            m = IPV4_RE.search(text)
            if m:
                violations.append(f"[IPV4] {rel}: matched {m.group(0)!r}")

        # 7. Dynamic runtime OS username / home-dir / hostname tokens
        for tok, rx in zip(runtime_tokens, runtime_rxs):
            if rx.search(text):
                violations.append(f"[RUNTIME_PII] {rel}: matched runtime identity token (len={len(tok)})")

    return violations


def check_scope_hygiene(repo_root: Path = REPO_ROOT) -> list[str]:
    """Block therapeutic / immunology / drug-discovery claim framing in authored code & docs."""
    violations: list[str] = []
    for path in iter_repo_files(repo_root):
        rel_path = path.relative_to(repo_root)
        top = rel_path.parts[0]
        if top not in AUTHORED_SCOPE_DIRS and str(rel_path) not in AUTHORED_ROOT_FILES:
            continue
        if path.suffix.lower() not in {".py", ".md", ".txt", ".toml"}:
            continue
        text = path.read_text(encoding="utf-8")
        for rx in BANNED_CLAIM_REGEXES:
            m = rx.search(text)
            if m:
                violations.append(f"[CLAIM_FRAMING] {rel_path}: matched {m.group(0)!r}")
    return violations


def main() -> int:
    pii_issues = check_zero_pii(REPO_ROOT)
    scope_issues = check_scope_hygiene(REPO_ROOT)

    if pii_issues:
        print("ZERO-PII HYGIENE FAILURES:")
        for item in pii_issues:
            print("  -", item)
    if scope_issues:
        print("SCOPE HYGIENE FAILURES:")
        for item in scope_issues:
            print("  -", item)

    if pii_issues or scope_issues:
        return 1

    print(
        f"HYGIENE PASS: 0 PII violations, 0 PNG text chunks, 0 therapeutic/claim-framing violations "
        f"(publisher pseudonym `{ALLOWED_PSEUDONYM}` permitted)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

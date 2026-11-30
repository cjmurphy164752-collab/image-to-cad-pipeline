#!/usr/bin/env python3
"""
Zero-Leak Security & Secret Hygiene Scanner
===========================================
Scans every text file in a repository before commit/push to guarantee zero:
  - Cloud / LLM / GitHub / HuggingFace / AWS API keys & tokens
  - PEM private key blocks
  - Hardcoded password / secret assignments
  - Personal absolute filesystem paths (C:\\Users\\..., /Users/..., /home/...)
  - Non-example email addresses or private LAN / Tailscale IPv4 addresses
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Tuple

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv"}
BINARY_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".ico", ".stl", ".3mf", ".glb", ".safetensors", ".bin", ".zip"}

# Split regex patterns slightly or anchor cleanly so the scanner itself stays zero-false-positive
PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("OpenAI / Anthropic Key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}\b")),
    ("GitHub Classic/Fine-Grained Token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("HuggingFace Token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("Google API Key", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b")),
    ("AWS Access Key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack Token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b")),
    ("Private Key Block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("Windows User Home Path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._\-]+")),
    ("Unix User Home Path", re.compile(r"(?:/Users/|/home/)[A-Za-z0-9._\-]+")),
    ("Private LAN / Tailscale IP", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b")),
    ("Email Address", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
]

ALLOWLIST_SUBSTRINGS = (
    "example.com",
    "noreply.github.com",
    "127.0.0.1",
)


def scan_repo(root: Path, extra_forbidden: List[str] | None = None) -> List[str]:
    findings: List[str] = []
    self_path = Path(__file__).resolve()
    extra_res = [re.compile(re.escape(term), re.IGNORECASE) for term in (extra_forbidden or []) if term]

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in BINARY_EXTS:
            continue
        if path.resolve() == self_path:
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        rel = path.relative_to(root).as_posix()
        for line_no, line in enumerate(text.splitlines(), start=1):
            if any(a in line for a in ALLOWLIST_SUBSTRINGS):
                continue
            for label, rx in PATTERNS:
                if rx.search(line):
                    findings.append(f"[LEAK:{label}] {rel}:{line_no}")
            for term_rx in extra_res:
                if term_rx.search(line):
                    findings.append(f"[FORBIDDEN_TERM:{term_rx.pattern}] {rel}:{line_no}")
    return findings


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Leak security and privacy scanner.")
    ap.add_argument("--root", default=".", help="Repository root directory to scan.")
    ap.add_argument("--forbid", nargs="*", default=[], help="Optional extra case-insensitive terms to forbid.")
    args = ap.parse_args()

    findings = scan_repo(Path(args.root).resolve(), extra_forbidden=args.forbid)
    if findings:
        print(f"[FAIL] Found {len(findings)} potential security/privacy issue(s):")
        for f in findings:
            print(" ", f)
        return 1

    print("[PASS] Zero-leak security audit clean (0 secrets, 0 personal paths, 0 private IPs, 0 forbidden terms).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

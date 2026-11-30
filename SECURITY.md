# Security & Zero-Leak Policy

This repository is designed for **100% local-first 3D reconstruction and parametric CAD generation** with zero hardcoded credentials, telemetry, or environment-specific secrets.

## Built-In Safeguards

1. **No Embedded Credentials:** None of the scripts, workflows, or prompt templates contain API keys, HuggingFace tokens, printer serial numbers, cloud endpoints, or personal filesystem paths.
2. **Public Open-Weight Models Only:** All 7 local AI-3D checkpoints in `scripts/download_models.py` are fetched over HTTPS from public HuggingFace repositories without requiring authentication tokens.
3. **Localhost-Only Inference:** The ComfyUI ensemble orchestrator defaults to `http://127.0.0.1:8188` and refuses non-loopback hosts unless explicitly overridden via `--comfy-url`.
4. **Automated Pre-Commit Secret Audit:** Run the bundled zero-leak scanner before every commit or push:
   ```bash
   python scripts/security_audit.py --root .
   ```
   The audit checks every tracked and untracked text file for API key patterns (OpenAI, Anthropic, Google, GitHub, HuggingFace, AWS, Slack, Stripe), private key blocks, hardcoded credentials, private IPv4 addresses, email leaks, and absolute home directory paths.

## Reporting a Vulnerability

If you discover a security issue or accidental secret exposure, please open a private security advisory through GitHub Security Advisories rather than posting sensitive details in a public issue.

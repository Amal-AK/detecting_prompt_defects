#!/usr/bin/env python3
"""
Minimal, dependency-free .env loader.

Exists because API keys (ANTHROPIC_API_KEY / OPENAI_API_KEY) exported in
~/.bashrc don't reliably reach this shell — Claude Code's Bash tool replays a
captured shell snapshot rather than re-sourcing the profile per command, so
edits to ~/.bashrc after the snapshot was taken never show up here. A local
.env file read directly at script startup sidesteps that entirely.
"""

import os
from pathlib import Path


def load_dotenv_if_present(path: str = ".env") -> None:
    """
    .env always overrides the shell environment (not the other way around).
    That's backwards from typical dotenv precedence, but deliberate here: this
    exists specifically because the shell's own env can carry a stale/invalid
    key forward indefinitely (see module docstring) — deferring to it would
    silently defeat the whole point of having a .env override.
    """
    env_path = Path(path)
    if not env_path.exists():
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and value:
                os.environ[key] = value

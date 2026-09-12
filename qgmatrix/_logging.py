"""Small logging helper shared by the command-line oriented modules."""

from __future__ import annotations

from datetime import datetime


def log(message: object) -> None:
    """Print a message with the timestamp format used by the legacy scripts."""

    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")


__all__ = ["log"]

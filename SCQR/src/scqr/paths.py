"""Resolution of user-supplied relative paths.

A relative path is looked up in the current working directory first and then in
the SCQR project directory (the one containing ``configs/``, ``examples/`` and
``experiments/``), so commands such as ``--circuit examples/basic.py`` work from
any directory.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def candidates(path: str | Path) -> list[Path]:
    p = Path(path).expanduser()
    if p.is_absolute():
        return [p]
    return [Path.cwd() / p, PROJECT_ROOT / p]


def resolve(path: str | Path) -> Path | None:
    """First existing candidate, or ``None``."""
    return next((c for c in candidates(path) if c.exists()), None)


def not_found_message(kind: str, path: str | Path) -> str:
    tried = ", ".join(str(c) for c in candidates(path))
    return f"{kind} not found: {path} (looked in: {tried})"

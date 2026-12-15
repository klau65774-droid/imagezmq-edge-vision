"""Lazy OpenCV import so the base package stays usable without the vision extra."""

from __future__ import annotations

from typing import Any


def load_cv2() -> Any:
    """Import cv2 on first use.

    Raspberry Pi deployments often rely on the apt OpenCV module instead of the
    pip ``vision`` extra. Importing the package itself must not require either.
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for this operation; install the vision extra "
            "or provide a system cv2 module"
        ) from exc
    return cv2

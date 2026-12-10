"""Typed, layer-scoped errors shared by every guard layer."""

from __future__ import annotations


class GuardError(RuntimeError):
    """A fail-closed guard failure.

    ``layer`` says which guard produced the failure, ``code`` is a stable
    machine-readable verdict (so callers never have to parse prose), and
    ``detail`` carries the evidence used to reach the verdict.
    """

    def __init__(self, layer: str, code: str, message: str, detail: dict | None = None):
        super().__init__(f"[{layer}/{code}] {message}")
        self.layer = layer
        self.code = code
        self.message = message
        self.detail = detail or {}

    def to_dict(self) -> dict:
        return {
            "layer": self.layer,
            "code": self.code,
            "message": self.message,
            "detail": self.detail,
        }

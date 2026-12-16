"""Smoke tests for PulseLab Phase 0."""

import pulselab


def test_version() -> None:
    """Package exposes a version string."""
    assert isinstance(pulselab.__version__, str)
    assert pulselab.__version__ == "0.1.0"

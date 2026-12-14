"""Shared test fixtures."""
import importlib

import pytest


@pytest.fixture(autouse=True)
def _reference_flag_restored():
    """build.reference_only() is process-wide (ref_build / m1_gate / lifted_build set it at start): a test that runs
    one of them must not leak it into later tests."""
    b = importlib.import_module("polyzero.kernel.build")
    b._REFERENCE[0] = False
    yield
    b._REFERENCE[0] = False

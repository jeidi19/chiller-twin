"""Fixtures shared by the tests of the ML pipeline."""

from pathlib import Path

import pytest

from ml import generate as gen
from simulator.config import load_config

BASE = load_config(Path(__file__).parent.parent / "configs" / "default.yaml")


@pytest.fixture(scope="session")
def small_dataset(tmp_path_factory):
    """13 runs of 12 h: 5 normal (3 train, 1 val, 1 test) and 2 per fault (1 val, 1 test)."""
    path = tmp_path_factory.mktemp("small_dataset")
    gen.generate(path, BASE, n_normal=5, n_per_fault=2, seed=7)
    return path

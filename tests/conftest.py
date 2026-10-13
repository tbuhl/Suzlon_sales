"""Shared fixtures: the cached Suzlon dataset (data_cache/suzlon_parsed_data.pkl is committed)."""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from intel import common  # noqa: E402
from intel.bundle import build_intel  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    with open(ROOT / "data_cache" / "suzlon_parsed_data.pkl", "rb") as fh:
        return pickle.load(fh)


@pytest.fixture(scope="session")
def orders(raw):
    return common.prepare_orders(raw["orders"])


@pytest.fixture(scope="session")
def platforms(raw):
    return common.prepare_platforms(raw["platforms"])


@pytest.fixture(scope="session")
def results():
    previous = os.getcwd()
    os.chdir(ROOT)  # the loaders use paths relative to the working directory
    try:
        return common.load_quarterly_results()
    finally:
        os.chdir(previous)


@pytest.fixture(scope="session")
def intel(raw, results):
    previous = os.getcwd()
    os.chdir(ROOT)
    try:
        return build_intel(raw["economy"], raw["orders"], raw["platforms"], raw["fx_yearly"], results)
    finally:
        os.chdir(previous)

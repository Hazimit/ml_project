from pathlib import Path

import pandas as pd
import pytest

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture
def data_dir():
    return DATA_DIR


@pytest.fixture
def sample_df():
    """Первые 10 строк исходного Airlines.csv, значения известны заранее."""
    return pd.read_csv(DATA_DIR / "sample.csv")

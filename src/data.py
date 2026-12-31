"""Dataset download and loading utilities."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DATA_DIR = Path("data")
DATA_PATH = DATA_DIR / "Telco-Customer-Churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Download the IBM sample CSV if needed and return it as a DataFrame."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading dataset to {path} ...")
        urlretrieve(DATA_URL, path)
    return pd.read_csv(path)

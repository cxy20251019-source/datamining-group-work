"""UCI Bank Marketing (Moro, Rita & Cortez, 2014), https://doi.org/10.24432/C5K306."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "01_数据/raw"
DATA = ROOT / "01_数据/processed"
OUT = ROOT / "03_报告/results"
SEED = 42
FIELDS = ("age job marital education default balance housing loan contact day "
          "month duration campaign pdays previous poutcome y").split()
NUM = ["age", "previous", "loan_types"]
CAT = "job marital education default poutcome".split()


def read_raw(path):
    df = pd.read_csv(path, sep=";")
    if list(df) != FIELDS or set(df.y.dropna()) != {"yes", "no"}:
        raise ValueError("请核对旧版 bank.csv 表头和标签")
    return df

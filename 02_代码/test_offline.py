"""离线自检。临时生成的测试记录仅用于软件测试，运行后自动清除。"""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from unittest.mock import patch
import runpy
import shutil
import sys
import pandas as pd
from common import FIELDS, NUM, CAT


def zipped(name, data):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr(name, data)
    return buf.getvalue()


def main():
    assert not set(NUM + CAT) & set("balance contact day month duration campaign pdays y".split())
    rows = [[20+i%50, "unknown", "single", "primary", "no", i-25, "yes", "no",
             "cellular", 1, "may", 60, 1, 20 if i%2 else -1, i%2,
             "success" if i%2 else "unknown", "yes" if i%7==0 else "no"] for i in range(200)]
    raw = pd.DataFrame(rows, columns=FIELDS).to_csv(index=False, sep=";").encode()
    archive = zipped("bank.zip", zipped("bank.csv", raw))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        code = root / "code"
        shutil.copytree(Path(__file__).parent, code, ignore=shutil.ignore_patterns("__pycache__", ".venv"))
        sys.path.insert(0, str(code))
        sys.modules.pop("common")
        def run(name, *args):
            with patch.object(sys, "argv", [name, *args]):
                runpy.run_path(str(code / name), run_name="__main__")
        with patch("urllib.request.urlopen", return_value=BytesIO(archive)):
            run("01_collect.py", "--teacher-approved")
        assert (root / "01_数据/raw/bank.csv").read_bytes() == raw
        run("02_prepare.py")
        run("03_eda.py")
        run("04_model.py")
        out = root / "03_报告/results"
        assert not (out / "metrics.csv").exists()
        run("04_model.py", "--final")
        rank = pd.read_csv(out / "ranking.csv", index_col=0)
        assert len(rank) == 2 and (rank.selected == 8).all()
        metrics = pd.read_csv(out / "metrics.csv")
        assert (metrics[["tn", "fp", "fn", "tp"]].sum(axis=1) == 40).all()
        assert all((out / f"{p}.png").stat().st_size for p in ("exploration", "ranking"))
    print("离线自检通过，测试数据已清除。")


if __name__ == "__main__":
    main()

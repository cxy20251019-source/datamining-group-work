"""仅读取经教师确认的 UCI 旧版子样本。来源和许可见 05_其他。"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
from common import RAW, read_raw

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


def unpack(content):
    with ZipFile(BytesIO(content)) as outer:
        inner = outer.read("bank.zip")
    with ZipFile(BytesIO(inner)) as archive:
        return archive.read("bank.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-approved", action="store_true", required=True,
                        help="仅在教师确认来源、方式和字段后使用")
    parser.parse_args()
    if RAW.exists() and any(RAW.iterdir()):
        raise SystemExit("原始目录非空，停止以免覆盖。复跑请从第 02 步开始。")
    with urlopen(URL, timeout=60) as response:
        raw = unpack(response.read())
    df = read_raw(BytesIO(raw))
    meta = dict(url=URL, file="bank.zip/bank.csv", rows=len(df), columns=list(df),
                collected_utc=datetime.now(timezone.utc).isoformat(),
                sha256=hashlib.sha256(raw).hexdigest())
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / "bank.csv").open("xb") as f:
        f.write(raw)
    (RAW / "source.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(meta)


if __name__ == "__main__":
    main()

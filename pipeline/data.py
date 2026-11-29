"""Fetches the raw dataset from the UCI Machine Learning Repository.

    python -m pipeline.data data/

Bank Marketing, by S. Moro, P. Cortez and P. Rita (2014), licensed CC BY 4.0.
https://archive.ics.uci.edu/dataset/222/bank+marketing
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
FILE = "bank-additional-full.csv"
EXPECTED_ROWS = 41188


def fetch(folder: Path) -> Path:
    """Downloads the dataset into `folder` unless it is already there. Returns the CSV's path."""
    target = folder / FILE
    if target.exists():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "mlops-pipeline-sagemaker"})
    with urllib.request.urlopen(request, timeout=60) as response:
        outer = zipfile.ZipFile(io.BytesIO(response.read()))
    # The download is a zip of zips; the file we want is inside bank-additional.zip.
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
    name = next(entry for entry in inner.namelist() if entry.endswith(FILE))
    content = inner.read(name)
    rows = content.count(b"\n") - 1
    if rows != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} rows in {FILE}, found {rows}")
    target.write_bytes(content)
    return target


if __name__ == "__main__":
    print(fetch(Path(sys.argv[1] if len(sys.argv) > 1 else "data")))

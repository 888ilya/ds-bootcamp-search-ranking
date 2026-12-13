import csv
import gzip
from pathlib import Path

base = Path(r"DS Bootcamp Classic ML + LLM 27w1")
with gzip.open(base / "train.csv.gz", "rt", encoding="utf-8", newline="") as f:
    r = csv.DictReader(f)
    seen = set()
    for row in r:
        q = row["query"]
        if q not in seen:
            seen.add(q)
            print(f"cat={row['category']} t={row['target']} | Q: {q!r} || T: {row['title']!r}")
        if len(seen) >= 25:
            break

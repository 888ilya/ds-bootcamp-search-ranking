import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(r"DS Bootcamp Classic ML + LLM 27w1")


def check():
    # Check pctr distribution by day and by search_size bucket, and check why [0.1-0.2) > [0.2-0.3)
    by_day_pctr_hist = defaultdict(Counter)
    by_cat_pctr = defaultdict(lambda: [0, 0.0, 0, 0])  # n, sum_pctr, t1, t3
    by_uk_pctr = defaultdict(lambda: [0, 0.0, 0, 0])

    with gzip.open(BASE / "train.csv.gz", "rt", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            d = int(row["day"])
            p = float(row["pctr"])
            t = int(row["target"])
            b = min(9, int(p * 10))
            by_day_pctr_hist[d][b] += 1

            c = row["category"]
            by_cat_pctr[c][0] += 1
            by_cat_pctr[c][1] += p
            if t == 1:
                by_cat_pctr[c][2] += 1
            elif t == 3:
                by_cat_pctr[c][3] += 1

            uk = (row["user_known"], int(p * 10))
            by_uk_pctr[uk][0] += 1
            by_uk_pctr[uk][1] += p
            if t == 1:
                by_uk_pctr[uk][2] += 1
            elif t == 3:
                by_uk_pctr[uk][3] += 1

    print("=== pctr bucket share by day ===")
    for d in sorted(by_day_pctr_hist):
        tot = sum(by_day_pctr_hist[d].values())
        shares = {b: round(by_day_pctr_hist[d][b] / tot, 3) for b in range(5)}
        print(f"Day {d}: {shares}")

    print("\n=== Top 10 categories by count ===")
    for c, (n, sp, t1, t3) in sorted(by_cat_pctr.items(), key=lambda x: -x[1][0])[:10]:
        print(f"Cat {c:>4s}: n={n:7d}, mean_pctr={sp/n:.4f}, t1={t1/n:.4%}, t3={t3/n:.4%}")

    print("\n=== user_known x pctr_bin ===")
    for k in sorted(by_uk_pctr):
        if k[1] <= 4:
            n, sp, t1, t3 = by_uk_pctr[k]
            print(f"uk={k[0]}, bin={k[1]}: n={n:7d}, t1={t1/n:.4%}, t3={t3/n:.4%}")


if __name__ == "__main__":
    check()

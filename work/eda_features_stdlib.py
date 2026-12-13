import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(r"DS Bootcamp Classic ML + LLM 27w1")

NUM_COLS = [
    "pctr", "price", "item_age_days",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]

SEARCH_CONST_CHECK = [
    "day", "category", "query", "user_known", "user_history_present",
    "user_views_7d", "user_logcat_views_7d", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
]


def reservoir_stats(vals):
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    return (s[0], s[int(0.01 * n)], s[n // 2], s[int(0.99 * n)], s[-1])


def run():
    # Track constancy within search_id on train (first 200k rows) and test (first 200k rows)
    for fname in ("train.csv.gz", "test.csv.gz"):
        print(f"\n================ {fname} ================")
        search_vals = defaultdict(lambda: defaultdict(set))
        num_samples = defaultdict(list)
        hidden_query = 0
        hidden_title = 0
        sample_rows = []
        cat_set = Counter()
        zero_price = 0
        neg_price = 0
        neg_age = 0

        # Also check pctr calibration vs target=1 and target=3 on train
        pctr_bins = defaultdict(lambda: [0, 0, 0])  # n, t1, t3
        total_rows = 0

        with gzip.open(BASE / fname, "rt", encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            for idx, row in enumerate(r):
                total_rows += 1
                if "[скрыто]" in row["query"]:
                    hidden_query += 1
                if "[скрыто]" in row["title"]:
                    hidden_title += 1
                cat_set[row["category"]] += 1

                if row["price"] != "":
                    p = float(row["price"])
                    if p == 0:
                        zero_price += 1
                    elif p < 0:
                        neg_price += 1
                if row["item_age_days"] != "" and float(row["item_age_days"]) < 0:
                    neg_age += 1

                if idx < 200000:
                    sid = row["search_id"]
                    for col in SEARCH_CONST_CHECK:
                        search_vals[col][sid].add(row[col])
                    search_vals["location_id"][sid].add(row["location_id"])

                # Strided sample ~100k rows for quantiles
                if idx % 30 == 0:
                    for col in NUM_COLS:
                        v = row[col]
                        if v != "":
                            num_samples[col].append(float(v))

                if idx < 5:
                    sample_rows.append((row["query"], row["title"], row["category"], row["price"], row["pctr"]))

                if fname == "train.csv.gz":
                    b = min(9, int(float(row["pctr"]) * 10))
                    t = int(row["target"])
                    pctr_bins[b][0] += 1
                    if t == 1:
                        pctr_bins[b][1] += 1
                    elif t == 3:
                        pctr_bins[b][2] += 1

        print(f"Total rows: {total_rows}, [скрыто] in query: {hidden_query}, in title: {hidden_title}")
        print(f"price==0: {zero_price}, price<0: {neg_price}, item_age_days<0: {neg_age}")
        print("Within-search variation (among first 200k rows):")
        for col in SEARCH_CONST_CHECK + ["location_id"]:
            multi = sum(1 for vs in search_vals[col].values() if len(vs) > 1)
            print(f"  {col:34s}: searches_with_>1_val = {multi} / {len(search_vals[col])}")

        print("Sample quantiles (min / p01 / p50 / p99 / max):")
        for col in NUM_COLS:
            st = reservoir_stats(num_samples[col])
            if st:
                print(f"  {col:34s}: n={len(num_samples[col]):6d} | {st[0]:.4g} / {st[1]:.4g} / {st[2]:.4g} / {st[3]:.4g} / {st[4]:.4g}")

        if fname == "train.csv.gz":
            print("pctr decile vs target rates:")
            for b in sorted(pctr_bins):
                n, t1, t3 = pctr_bins[b]
                print(f"  [{b/10:.1f}-{(b+1)/10:.1f}): n={n:7d}, t1={t1/n:.4%}, t3={t3/n:.4%}")


if __name__ == "__main__":
    run()

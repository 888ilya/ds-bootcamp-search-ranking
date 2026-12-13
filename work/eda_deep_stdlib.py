import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(r"DS Bootcamp Classic ML + LLM 27w1")


def deep_eda():
    day_target = defaultdict(Counter)
    day_search_sizes = defaultdict(Counter)
    day_user_known = defaultdict(Counter)
    day_user_hist = defaultdict(Counter)
    day_pctr_sum = defaultdict(float)
    day_rows = Counter()
    day_cat_counts = defaultdict(Counter)

    # Check lexical overlap vs target on a sample / all train
    overlap_stats = defaultdict(lambda: [0, 0, 0])  # [n, sum_t1, sum_t3]

    with gzip.open(BASE / "train.csv.gz", "rt", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            d = int(row["day"])
            t = int(row["target"])
            sid = row["search_id"]
            day_rows[d] += 1
            day_target[d][t] += 1
            day_search_sizes[d][sid] += 1
            day_user_known[d][row["user_known"]] += 1
            day_user_hist[d][row["user_history_present"]] += 1
            day_pctr_sum[d] += float(row["pctr"])
            day_cat_counts[d][row["category"]] += 1

            q = set(row["query"].lower().split())
            ti = set(row["title"].lower().split())
            ov = len(q & ti) > 0
            key = ("q_in_t" if ov else "no_ov", row["user_item_views_7d"] not in ("", "0"))
            overlap_stats[key][0] += 1
            if t == 1:
                overlap_stats[key][1] += 1
            elif t == 3:
                overlap_stats[key][2] += 1

    print("=== TRAIN BY DAY ===")
    for d in sorted(day_rows):
        n = day_rows[d]
        sizes = sorted(day_search_sizes[d].values())
        t0, t1, t3 = day_target[d][0], day_target[d][1], day_target[d][3]
        print(
            f"Day {d}: rows={n}, searches={len(sizes)}, "
            f"size_med/p90={sizes[len(sizes)//2]}/{sizes[int(len(sizes)*0.9)]}, "
            f"t1_rate={t1/n:.4%}, t3_rate={t3/n:.4%}, mean_pctr={day_pctr_sum[d]/n:.5f}, "
            f"user_known={day_user_known[d]['1']/n:.2%}, user_hist={day_user_hist[d]['1']/n:.2%}"
        )

    print("\n=== TEST BY DAY ===")
    test_day_rows = Counter()
    test_day_sizes = defaultdict(Counter)
    test_day_uk = defaultdict(Counter)
    test_day_uh = defaultdict(Counter)
    test_day_pctr = defaultdict(float)
    with gzip.open(BASE / "test.csv.gz", "rt", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            d = int(row["day"])
            sid = row["search_id"]
            test_day_rows[d] += 1
            test_day_sizes[d][sid] += 1
            test_day_uk[d][row["user_known"]] += 1
            test_day_uh[d][row["user_history_present"]] += 1
            test_day_pctr[d] += float(row["pctr"])

    for d in sorted(test_day_rows):
        n = test_day_rows[d]
        sizes = sorted(test_day_sizes[d].values())
        print(
            f"Day {d}: rows={n}, searches={len(sizes)}, "
            f"size_med/p90={sizes[len(sizes)//2]}/{sizes[int(len(sizes)*0.9)]}, "
            f"mean_pctr={test_day_pctr[d]/n:.5f}, "
            f"user_known={test_day_uk[d]['1']/n:.2%}, user_hist={test_day_uh[d]['1']/n:.2%}"
        )

    print("\n=== TARGET RATES BY (Q_IN_T, VIEWED_ITEM_7D) ===")
    for k, (cnt, t1, t3) in sorted(overlap_stats.items()):
        print(f"{k}: n={cnt}, t1={t1/cnt:.4%}, t3={t3/cnt:.4%}")


if __name__ == "__main__":
    deep_eda()

import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(r"DS Bootcamp Classic ML + LLM 27w1")


def dcg_at_10(targets):
    s = 0.0
    for i, t in enumerate(targets[:10], start=1):
        if t:
            s += t / math.log2(i + 1)
    return s


def eval_ndcg(rows_by_search, score_fn):
    total = 0.0
    cnt = 0
    for sid, items in rows_by_search.items():
        # ideal
        t_sorted = sorted((t for _, t, _ in items), reverse=True)
        idcg = dcg_at_10(t_sorted)
        if idcg <= 0:
            continue
        ranked = sorted(items, key=lambda x: (-score_fn(x), x[0]))
        dcg = dcg_at_10([t for _, t, _ in ranked])
        total += dcg / idcg
        cnt += 1
    return total / cnt if cnt else 0.0, cnt


def analyze():
    missing_train = Counter()
    missing_test = Counter()

    train_items = set()
    train_queries = set()
    train_cats = set()
    train_locs = set()

    test_items = set()
    test_queries = set()
    test_cats = set()
    test_locs = set()

    train_search_sizes = Counter()
    test_search_sizes = Counter()

    # For per-day NDCG of pctr and zero baseline
    by_day_searches = defaultdict(lambda: defaultdict(list))
    train_user_known = Counter()
    train_user_hist = Counter()
    test_user_known = Counter()
    test_user_hist = Counter()

    with gzip.open(BASE / "train.csv.gz", "rt", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        cols_train = r.fieldnames
        n_train = 0
        for row in r:
            n_train += 1
            for k, v in row.items():
                if v == "":
                    missing_train[k] += 1
            sid = row["search_id"]
            iid = row["item_id"]
            day = int(row["day"])
            pctr = float(row["pctr"]) if row["pctr"] != "" else 0.0
            tgt = int(row["target"])
            train_search_sizes[sid] += 1
            train_items.add(iid)
            train_queries.add(row["query"])
            train_cats.add(row["category"])
            train_locs.add(row["location_id"])
            train_user_known[row["user_known"]] += 1
            train_user_hist[row["user_history_present"]] += 1
            by_day_searches[day][sid].append((iid, tgt, pctr))

    with gzip.open(BASE / "test.csv.gz", "rt", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        cols_test = r.fieldnames
        n_test = 0
        for row in r:
            n_test += 1
            for k, v in row.items():
                if v == "":
                    missing_test[k] += 1
            sid = row["search_id"]
            test_search_sizes[sid] += 1
            test_items.add(row["item_id"])
            test_queries.add(row["query"])
            test_cats.add(row["category"])
            test_locs.add(row["location_id"])
            test_user_known[row["user_known"]] += 1
            test_user_hist[row["user_history_present"]] += 1

    print(f"Train rows: {n_train}, searches: {len(train_search_sizes)}")
    print(f"Test rows:  {n_test}, searches: {len(test_search_sizes)}")
    print("Train missing:", {k: missing_train[k] for k in cols_train if missing_train[k]})
    print("Test missing: ", {k: missing_test[k] for k in cols_test if missing_test[k]})

    tr_sizes = sorted(train_search_sizes.values())
    te_sizes = sorted(test_search_sizes.values())
    print(f"Train search size min/med/p90/max: {tr_sizes[0]}/{tr_sizes[len(tr_sizes)//2]}/{tr_sizes[int(len(tr_sizes)*0.9)]}/{tr_sizes[-1]}")
    print(f"Test search size  min/med/p90/max: {te_sizes[0]}/{te_sizes[len(te_sizes)//2]}/{te_sizes[int(len(te_sizes)*0.9)]}/{te_sizes[-1]}")

    print(f"Unique items: train={len(train_items)}, test={len(test_items)}, overlap={len(train_items & test_items)} ({len(train_items & test_items)/len(test_items):.1%})")
    print(f"Unique queries: train={len(train_queries)}, test={len(test_queries)}, overlap={len(train_queries & test_queries)} ({len(train_queries & test_queries)/len(test_queries):.1%})")
    print(f"Unique categories: train={len(train_cats)}, test={len(test_cats)}, overlap={len(train_cats & test_cats)}")
    print(f"Unique locations: train={len(train_locs)}, test={len(test_locs)}, overlap={len(train_locs & test_locs)}")
    print("Train user_known:", dict(train_user_known), "user_hist:", dict(train_user_hist))
    print("Test  user_known:", dict(test_user_known), "user_hist:", dict(test_user_hist))

    print("\n--- Baselines by day on train ---")
    all_searches = {}
    for d in sorted(by_day_searches):
        ds = by_day_searches[d]
        all_searches.update(ds)
        z_score, n_pos = eval_ndcg(ds, lambda x: 0.0)
        p_score, _ = eval_ndcg(ds, lambda x: x[2])
        print(f"Day {d}: searches={len(ds)}, pos_searches={n_pos} ({n_pos/len(ds):.1%}), zero_ndcg={z_score:.6f}, pctr_ndcg={p_score:.6f}")

    z_all, n_pos_all = eval_ndcg(all_searches, lambda x: 0.0)
    p_all, _ = eval_ndcg(all_searches, lambda x: x[2])
    print(f"ALL TRAIN: searches={len(all_searches)}, pos_searches={n_pos_all}, zero_ndcg={z_all:.6f}, pctr_ndcg={p_all:.6f}")


if __name__ == "__main__":
    analyze()

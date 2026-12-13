"""Polars + NumPy feature engineering pipeline for search ad ranking."""
from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from typing import List, Tuple

import numpy as np
import polars as pl

from text_features import (
    compute_gpu_embeddings_similarity,
    compute_tfidf_svd_similarities,
    extract_pair_lexical_features,
    normalize_text,
)

SCHEMA_OVERRIDES = {
    "search_id": pl.String,
    "item_id": pl.String,
    "day": pl.Int8,
    "pctr": pl.Float32,
    "price": pl.Float32,
    "item_age_days": pl.Float32,
    "category": pl.Int32,
    "location_id": pl.Int32,
    "query": pl.String,
    "title": pl.String,
    "user_known": pl.Float32,
    "user_history_present": pl.Float32,
    "user_views_7d": pl.Float32,
    "user_item_views_7d": pl.Float32,
    "user_logcat_views_7d": pl.Float32,
    "user_item_hours_since_view": pl.Float32,
    "user_logcat_view_share_7d": pl.Float32,
    "user_logcat_hours_since_view": pl.Float32,
    "user_logcat_median_view_price_7d": pl.Float32,
    "price_vs_user_logcat_median_7d": pl.Float32,
    "target": pl.Int8,
}


def _hash64(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


def build_and_save_features(
    data_dir: Path,
    work_dir: Path,
    use_gpu_emb: bool = True,
    emb_model: str = "cointegrated/rubert-tiny2",
) -> Tuple[Path, Path]:
    """Load train.csv.gz and test.csv.gz, compute features, and save Parquet files."""
    work_dir.mkdir(parents=True, exist_ok=True)
    train_pq = work_dir / "train_features.parquet"
    test_pq = work_dir / "test_features.parquet"
    if train_pq.exists() and test_pq.exists():
        print(f"[Features] Found cached {train_pq} and {test_pq}, skipping rebuild.")
        return train_pq, test_pq

    print("[Features] Reading train.csv.gz and test.csv.gz with Polars...")
    tr_schema = dict(SCHEMA_OVERRIDES)
    te_schema = {k: v for k, v in SCHEMA_OVERRIDES.items() if k != "target"}

    df_tr = pl.read_csv(
        data_dir / "train.csv.gz",
        schema_overrides=tr_schema,
        null_values=[""],
    ).with_columns(pl.lit(1, dtype=pl.Int8).alias("is_train"))

    df_te = pl.read_csv(
        data_dir / "test.csv.gz",
        schema_overrides=te_schema,
        null_values=[""],
    ).with_columns(
        pl.lit(-1, dtype=pl.Int8).alias("target"),
        pl.lit(0, dtype=pl.Int8).alias("is_train"),
    )

    # Sort deterministically so groups are contiguous and item_id is ascending for tie-breaking
    df_tr = df_tr.sort(["day", "search_id", "item_id"])
    df_te = df_te.sort(["search_id", "item_id"])

    df = pl.concat([df_tr, df_te], how="diagonal")
    del df_tr, df_te
    gc.collect()

    # Fill missing query/title as empty strings after flagging missingness
    df = df.with_columns(
        pl.col("query").is_null().cast(pl.Float32).alias("query_missing"),
        pl.col("title").is_null().cast(pl.Float32).alias("title_missing_raw"),
        pl.col("query").fill_null("").alias("query"),
        pl.col("title").fill_null("").alias("title"),
    )

    # Map unique queries and titles to integer indices
    print("[Features] Indexing unique queries and titles...")
    q_series = df["query"].to_list()
    t_series = df["title"].to_list()

    q_vocab: dict[str, int] = {}
    q_idx = np.empty(len(q_series), dtype=np.int32)
    unique_queries: List[str] = []
    for i, s in enumerate(q_series):
        idx = q_vocab.get(s)
        if idx is None:
            idx = len(unique_queries)
            q_vocab[s] = idx
            unique_queries.append(s)
        q_idx[i] = idx
    del q_series, q_vocab

    t_vocab: dict[str, int] = {}
    t_idx = np.empty(len(t_series), dtype=np.int32)
    unique_titles: List[str] = []
    for i, s in enumerate(t_series):
        idx = t_vocab.get(s)
        if idx is None:
            idx = len(unique_titles)
            t_vocab[s] = idx
            unique_titles.append(s)
        t_idx[i] = idx
    del t_series, t_vocab

    # Normalized title hash for duplicate detection & title OOF target encoding
    unique_title_hashes = np.array(
        [_hash64(normalize_text(s)) for s in unique_titles], dtype=np.int64
    )
    title_norm_hash = unique_title_hashes[t_idx]
    del unique_title_hashes

    # Drop raw strings from df to keep RAM compact
    df = df.drop(["query", "title"]).with_columns(
        pl.Series("q_idx", q_idx, dtype=pl.Int32),
        pl.Series("title_norm_hash", title_norm_hash, dtype=pl.Int64),
    )
    del title_norm_hash
    gc.collect()

    # Step A1: Lexical + Russian stem4 + BM25 + number/latin conflict features
    print(f"[Features] Computing lexical & BM25 features ({len(unique_queries)} queries, {len(unique_titles)} titles)...")
    lex_mat, lex_names = extract_pair_lexical_features(unique_queries, unique_titles, q_idx, t_idx)

    # Step A2: TF-IDF word, char_wb, and TruncatedSVD cosine similarities
    print("[Features] Computing TF-IDF (word, char_wb) & SVD semantic similarities...")
    sim_mat, sim_names = compute_tfidf_svd_similarities(unique_queries, unique_titles, q_idx, t_idx)

    # Step A3: Optional GPU dense bi-encoder embeddings
    emb_sim = None
    if use_gpu_emb:
        emb_sim = compute_gpu_embeddings_similarity(
            unique_queries, unique_titles, q_idx, t_idx, model_name=emb_model
        )

    del unique_queries, unique_titles, q_idx, t_idx
    gc.collect()

    text_cols = [pl.Series(name, lex_mat[:, j], dtype=pl.Float32) for j, name in enumerate(lex_names)]
    text_cols += [pl.Series(name, sim_mat[:, j], dtype=pl.Float32) for j, name in enumerate(sim_names)]
    if emb_sim is not None:
        text_cols.append(pl.Series("emb_cos_sim", emb_sim, dtype=pl.Float32))

    df = df.with_columns(text_cols)
    del lex_mat, sim_mat, emb_sim, text_cols
    gc.collect()

    # Step B: Base numeric & interaction features
    print("[Features] Engineering tabular & domain interactions...")
    df = df.with_columns(
        pl.col("pctr").fill_null(0.0).clip(1e-5, 1.0 - 1e-5).alias("_pctr_clip"),
        (pl.col("price") == 0).cast(pl.Float32).alias("is_price_zero"),
        pl.col("price").fill_null(0.0).clip(0.0, None).log1p().alias("log_price"),
        pl.col("item_age_days").fill_null(0.0).clip(0.0, None).log1p().alias("log_age"),
        (pl.col("item_age_days") <= 1.0).cast(pl.Float32).alias("is_fresh_1d"),
        (pl.col("item_age_days") <= 7.0).cast(pl.Float32).alias("is_fresh_7d"),
        (pl.col("item_age_days") <= 30.0).cast(pl.Float32).alias("is_fresh_30d"),
        pl.col("user_views_7d").fill_null(0.0).clip(0.0, None).log1p().alias("log_user_views_7d"),
        (pl.col("user_item_views_7d").fill_null(0.0) > 0).cast(pl.Float32).alias("has_item_view_7d"),
        pl.col("user_item_views_7d").fill_null(0.0).clip(0.0, None).log1p().alias("log_user_item_views_7d"),
        pl.col("user_logcat_views_7d").fill_null(0.0).clip(0.0, None).log1p().alias("log_user_logcat_views_7d"),
        (pl.col("user_item_views_7d").fill_null(0.0) / (pl.col("user_views_7d").fill_null(0.0) + 1.0)).alias("item_view_share_7d"),
        (pl.col("user_item_views_7d").fill_null(0.0) / (pl.col("user_logcat_views_7d").fill_null(0.0) + 1.0)).alias("item_logcat_view_share_7d"),
        pl.col("user_item_hours_since_view").is_not_null().cast(pl.Float32).alias("has_item_hours"),
        pl.col("user_item_hours_since_view").clip(0.0, None).log1p().alias("log_item_hours"),
        pl.col("user_logcat_hours_since_view").is_not_null().cast(pl.Float32).alias("has_logcat_hours"),
        pl.col("user_logcat_hours_since_view").clip(0.0, None).log1p().alias("log_logcat_hours"),
        pl.col("user_logcat_median_view_price_7d").clip(0.0, None).log1p().alias("log_user_logcat_median_price"),
        pl.col("price_vs_user_logcat_median_7d").abs().alias("abs_price_vs_user_logcat_median"),
        (
            pl.col("user_item_views_7d").fill_null(0.0)
            / (pl.col("user_item_hours_since_view").fill_null(1e6).clip(0.0, None) + 1.0)
        ).alias("user_item_recency_score"),
        (pl.col("pctr").fill_null(0.0) * pl.col("tfidf_word_cos")).alias("pctr_x_tfidf_word"),
        (pl.col("pctr").fill_null(0.0) * pl.col("bm25_qt")).alias("pctr_x_bm25"),
        (pl.col("pctr").fill_null(0.0) * pl.col("user_item_views_7d").fill_null(0.0).log1p()).alias("pctr_x_item_views"),
    ).with_columns(
        (pl.col("_pctr_clip") / (1.0 - pl.col("_pctr_clip"))).log().cast(pl.Float32).alias("logit_pctr"),
        (pl.col("log_price") - pl.col("log_user_logcat_median_price")).alias("log_price_diff_user_med"),
    ).drop("_pctr_clip")

    if "emb_cos_sim" in df.columns:
        df = df.with_columns(
            (pl.col("pctr").fill_null(0.0) * pl.col("emb_cos_sim")).alias("pctr_x_emb_cos"),
        )

    # Step C: Unsupervised global popularity & category/location calibration
    print("[Features] Computing global frequency & category/location calibration...")
    df = df.with_columns(
        pl.len().over("item_id").cast(pl.Float32).log1p().alias("log_item_impr_cnt"),
        pl.len().over("title_norm_hash").cast(pl.Float32).log1p().alias("log_title_impr_cnt"),
        pl.len().over("q_idx").cast(pl.Float32).log1p().alias("log_query_impr_cnt"),
        pl.len().over("category").cast(pl.Float32).log1p().alias("log_cat_impr_cnt"),
        pl.len().over("location_id").cast(pl.Float32).log1p().alias("log_loc_impr_cnt"),
        pl.len().over(["category", "location_id"]).cast(pl.Float32).log1p().alias("log_cat_loc_impr_cnt"),
        # Category calibration of pctr, price, age
        (pl.col("pctr") - pl.col("pctr").mean().over("category")).alias("pctr_cat_diff"),
        (pl.col("pctr") / (pl.col("pctr").mean().over("category") + 1e-5)).alias("pctr_cat_ratio"),
        ((pl.col("pctr") - pl.col("pctr").mean().over("category")) / (pl.col("pctr").std().over("category").fill_null(0.0) + 1e-5)).alias("pctr_cat_z"),
        (pl.col("log_price") - pl.col("log_price").mean().over("category")).alias("log_price_cat_diff"),
        ((pl.col("log_price") - pl.col("log_price").mean().over("category")) / (pl.col("log_price").std().over("category").fill_null(0.0) + 1e-4)).alias("log_price_cat_z"),
        (pl.col("log_age") - pl.col("log_age").mean().over("category")).alias("log_age_cat_diff"),
        ((pl.col("log_age") - pl.col("log_age").mean().over("category")) / (pl.col("log_age").std().over("category").fill_null(0.0) + 1e-4)).alias("log_age_cat_z"),
        (pl.col("log_price") - pl.col("log_price").mean().over(["category", "location_id"])).alias("log_price_cat_loc_diff"),
        ((pl.col("log_price") - pl.col("log_price").mean().over(["category", "location_id"])) / (pl.col("log_price").std().over(["category", "location_id"]).fill_null(0.0) + 1e-4)).alias("log_price_cat_loc_z"),
    )

    # Step D: Within-search (search_id) relative & ranking features
    print("[Features] Computing within-search relative & rank features...")
    df = df.with_columns(
        pl.len().over("search_id").cast(pl.Float32).alias("search_size"),
        pl.len().over(["search_id", "title_norm_hash"]).cast(pl.Float32).alias("title_dup_in_search"),
        (pl.col("user_item_views_7d").fill_null(0.0).max().over("search_id") > 0).cast(pl.Float32).alias("search_has_item_view"),
        (pl.col("pctr") / (pl.col("pctr").max().over("search_id") + 1e-6)).alias("pctr_s_ratio_max"),
        (pl.col("pctr") / (pl.col("pctr").mean().over("search_id") + 1e-6)).alias("pctr_s_ratio_mean"),
        (pl.col("pctr") == pl.col("pctr").max().over("search_id")).cast(pl.Float32).alias("is_max_pctr_in_search"),
        (pl.col("user_logcat_hours_since_view") - pl.col("user_logcat_hours_since_view").min().over("search_id")).alias("logcat_hours_s_diff_min"),
        (pl.col("log_price") - pl.col("log_price").min().over("search_id")).alias("log_price_s_diff_min"),
        (pl.col("log_age") - pl.col("log_age").min().over("search_id")).alias("log_age_s_diff_min"),
    )

    rel_cols = [
        "pctr", "logit_pctr", "log_price", "log_age",
        "bm25_qt", "tfidf_word_cos", "tfidf_char_cos", "svd_char_cos", "stem4_q_cov",
        "user_item_views_7d", "user_logcat_views_7d", "abs_price_vs_user_logcat_median",
    ]
    if "emb_cos_sim" in df.columns:
        rel_cols.append("emb_cos_sim")

    rel_exprs = []
    for c in rel_cols:
        filled = pl.col(c).fill_null(0.0) if c in ("user_item_views_7d", "user_logcat_views_7d") else pl.col(c)
        rel_exprs.extend([
            (filled - filled.mean().over("search_id")).cast(pl.Float32).alias(f"{c}_s_diff_mean"),
            ((filled - filled.mean().over("search_id")) / (filled.std().over("search_id").fill_null(0.0) + 1e-5)).cast(pl.Float32).alias(f"{c}_s_z"),
            (filled - filled.max().over("search_id")).cast(pl.Float32).alias(f"{c}_s_diff_max"),
            (filled.rank(method="average", descending=True).over("search_id") / pl.col("search_size")).cast(pl.Float32).alias(f"{c}_s_rank_desc"),
        ])

    df = df.with_columns(rel_exprs)
    gc.collect()

    # Cast all float64 columns to float32 to keep disk and RAM small
    float64_cols = [name for name, dtype in df.schema.items() if dtype == pl.Float64]
    if float64_cols:
        df = df.with_columns([pl.col(c).cast(pl.Float32) for c in float64_cols])

    print(f"[Features] Total columns: {len(df.columns)}. Saving train & test Parquet...")
    df.filter(pl.col("is_train") == 1).drop("is_train").write_parquet(train_pq)
    df.filter(pl.col("is_train") == 0).drop(["is_train", "target"]).write_parquet(test_pq)

    del df
    gc.collect()
    print(f"[Features] Saved {train_pq} and {test_pq}")
    return train_pq, test_pq

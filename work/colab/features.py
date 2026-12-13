"""Memory-safe staged Polars + NumPy feature engineering pipeline for search ad ranking."""
from __future__ import annotations

import gc
import hashlib
import pickle
import sys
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


def _log_mem(tag: str) -> None:
    rss_gb = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                    break
    except OSError:
        pass
    print(f"[Features] {tag} (RSS={rss_gb:.2f} GB)", flush=True)


def _hash64(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


def _add_within_search_features(df: pl.DataFrame, has_emb: bool) -> pl.DataFrame:
    """Add within-search relative, z-score, and rank features in small RAM-friendly batches."""
    df = df.with_columns(
        pl.len().over("search_id").cast(pl.Float32).alias("search_size"),
        pl.len().over(["search_id", "title_norm_hash"]).cast(pl.Float32).alias("title_dup_in_search"),
        (pl.col("user_item_views_7d").fill_null(0.0).max().over("search_id") > 0).cast(pl.Float32).alias("search_has_item_view"),
        (pl.col("pctr") / (pl.col("pctr").max().over("search_id") + 1e-6)).cast(pl.Float32).alias("pctr_s_ratio_max"),
        (pl.col("pctr") / (pl.col("pctr").mean().over("search_id") + 1e-6)).cast(pl.Float32).alias("pctr_s_ratio_mean"),
        (pl.col("pctr") == pl.col("pctr").max().over("search_id")).cast(pl.Float32).alias("is_max_pctr_in_search"),
        (pl.col("user_logcat_hours_since_view") - pl.col("user_logcat_hours_since_view").min().over("search_id")).cast(pl.Float32).alias("logcat_hours_s_diff_min"),
        (pl.col("log_price") - pl.col("log_price").min().over("search_id")).cast(pl.Float32).alias("log_price_s_diff_min"),
        (pl.col("log_age") - pl.col("log_age").min().over("search_id")).cast(pl.Float32).alias("log_age_s_diff_min"),
    )

    rel_cols = [
        "pctr", "logit_pctr", "log_price", "log_age",
        "bm25_qt", "tfidf_word_cos", "tfidf_char_cos", "svd_char_cos", "stem4_q_cov",
        "user_item_views_7d", "user_logcat_views_7d", "abs_price_vs_user_logcat_median",
    ]
    if has_emb:
        rel_cols.append("emb_cos_sim")

    # Process 3 columns per batch to avoid Polars multi-window memory spikes
    for start in range(0, len(rel_cols), 3):
        batch = rel_cols[start:start + 3]
        exprs = []
        for c in batch:
            filled = pl.col(c).fill_null(0.0) if c in ("user_item_views_7d", "user_logcat_views_7d") else pl.col(c)
            exprs.extend([
                (filled - filled.mean().over("search_id")).cast(pl.Float32).alias(f"{c}_s_diff_mean"),
                ((filled - filled.mean().over("search_id")) / (filled.std().over("search_id").fill_null(0.0) + 1e-5)).cast(pl.Float32).alias(f"{c}_s_z"),
                (filled - filled.max().over("search_id")).cast(pl.Float32).alias(f"{c}_s_diff_max"),
                (filled.rank(method="average", descending=True).over("search_id") / pl.col("search_size")).cast(pl.Float32).alias(f"{c}_s_rank_desc"),
            ])
        df = df.with_columns(exprs)
        gc.collect()

    return df


def build_and_save_features(
    data_dir: Path,
    work_dir: Path,
    use_gpu_emb: bool = True,
    emb_model: str = "cointegrated/rubert-tiny2",
) -> Tuple[Path, Path]:
    """Load train.csv.gz and test.csv.gz, compute features in staged low-RAM steps, and save Parquet files."""
    work_dir.mkdir(parents=True, exist_ok=True)
    train_pq = work_dir / "train_features.parquet"
    test_pq = work_dir / "test_features.parquet"
    if train_pq.exists() and test_pq.exists():
        print(f"[Features] Found cached {train_pq} and {test_pq}, skipping rebuild.", flush=True)
        return train_pq, test_pq

    base_pq = work_dir / "_tmp_base.parquet"
    texts_pkl = work_dir / "_tmp_texts.pkl"
    lex_npy = work_dir / "_tmp_lex.npy"
    sim_npy = work_dir / "_tmp_sim.npy"
    emb_npy = work_dir / "emb_cos_sim.npy"

    # Stage 1A: Read CSVs, deduplicate query/title, save compact base parquet
    if not base_pq.exists() or not texts_pkl.exists():
        _log_mem("Reading train.csv.gz and test.csv.gz...")
        tr_schema = dict(SCHEMA_OVERRIDES)
        te_schema = {k: v for k, v in SCHEMA_OVERRIDES.items() if k != "target"}

        df_tr = pl.read_csv(
            data_dir / "train.csv.gz", schema_overrides=tr_schema, null_values=[""]
        ).with_columns(pl.lit(1, dtype=pl.Int8).alias("is_train")).sort(["day", "search_id", "item_id"])

        df_te = pl.read_csv(
            data_dir / "test.csv.gz", schema_overrides=te_schema, null_values=[""]
        ).with_columns(
            pl.lit(-1, dtype=pl.Int8).alias("target"),
            pl.lit(0, dtype=pl.Int8).alias("is_train"),
        ).sort(["search_id", "item_id"])

        df = pl.concat([df_tr, df_te], how="diagonal")
        del df_tr, df_te
        gc.collect()

        df = df.with_columns(
            pl.col("query").is_null().cast(pl.Float32).alias("query_missing"),
            pl.col("title").is_null().cast(pl.Float32).alias("title_missing_raw"),
            pl.col("query").fill_null("").alias("query"),
            pl.col("title").fill_null("").alias("title"),
        )

        _log_mem("Indexing unique queries and titles...")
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

        unique_title_hashes = np.array([_hash64(normalize_text(s)) for s in unique_titles], dtype=np.int64)
        title_norm_hash = unique_title_hashes[t_idx]
        del unique_title_hashes

        df = df.drop(["query", "title"]).with_columns(
            pl.Series("q_idx", q_idx, dtype=pl.Int32),
            pl.Series("title_norm_hash", title_norm_hash, dtype=pl.Int64),
        )
        del title_norm_hash
        df.write_parquet(base_pq)
        with texts_pkl.open("wb") as f:
            pickle.dump((unique_queries, unique_titles, q_idx, t_idx), f, protocol=pickle.HIGHEST_PROTOCOL)
        del df, unique_queries, unique_titles, q_idx, t_idx
        gc.collect()
        _log_mem("Stage 1A complete (base saved)")

    # Stage 1B: Text, IR, and GPU embedding features (without Polars DataFrame in RAM)
    lex_names = [
        "q_len", "t_len", "t_to_q_len_ratio",
        "q_n_words", "t_n_words", "t_to_q_word_ratio",
        "q_has_hidden", "t_has_hidden", "t_missing", "t_upper_ratio",
        "exact_match", "q_in_t", "t_in_q", "first_q_word_in_t", "last_q_word_in_t",
        "tok_q_cov", "tok_t_cov", "tok_jaccard",
        "stem4_q_cov", "stem4_t_cov", "stem4_jaccard",
        "bigram_q_cov", "ordered_match_ratio",
        "q_num_cnt", "t_num_cnt", "num_q_cov", "num_conflict",
        "q_latin_cnt", "t_latin_cnt", "latin_q_cov", "latin_conflict",
        "bm25_qt",
    ]
    sim_names = ["tfidf_word_cos", "tfidf_char_cos", "svd_char_cos"]

    need_lex = not lex_npy.exists()
    need_sim = not sim_npy.exists()
    need_emb = use_gpu_emb and not emb_npy.exists()

    if need_lex or need_sim or need_emb:
        with texts_pkl.open("rb") as f:
            unique_queries, unique_titles, q_idx, t_idx = pickle.load(f)

        if need_lex:
            _log_mem(f"Computing lexical & BM25 ({len(unique_queries)} q, {len(unique_titles)} t)...")
            lex_mat, lex_names = extract_pair_lexical_features(unique_queries, unique_titles, q_idx, t_idx)
            np.save(lex_npy, lex_mat)
            del lex_mat
            gc.collect()

        if need_sim:
            _log_mem("Computing TF-IDF (word, char_wb) & SVD similarities...")
            sim_mat, sim_names = compute_tfidf_svd_similarities(unique_queries, unique_titles, q_idx, t_idx)
            np.save(sim_npy, sim_mat)
            del sim_mat
            gc.collect()

        if need_emb:
            _log_mem("Computing GPU bi-encoder cosine similarity...")
            emb_sim = compute_gpu_embeddings_similarity(
                unique_queries, unique_titles, q_idx, t_idx, model_name=emb_model
            )
            if emb_sim is not None:
                np.save(emb_npy, emb_sim)
            del emb_sim
            gc.collect()

        del unique_queries, unique_titles, q_idx, t_idx
        gc.collect()
        _log_mem("Stage 1B complete (text & embedding features saved)")

    # Stage 1C: Combine features, add tabular/calibration, then split train/test before window ops
    _log_mem("Assembling base + text features...")
    df = pl.read_parquet(base_pq)
    lex_mat = np.load(lex_npy, mmap_mode="r")
    sim_mat = np.load(sim_npy, mmap_mode="r")

    add_cols = [pl.Series(name, np.array(lex_mat[:, j], dtype=np.float32)) for j, name in enumerate(lex_names)]
    add_cols += [pl.Series(name, np.array(sim_mat[:, j], dtype=np.float32)) for j, name in enumerate(sim_names)]
    has_emb = emb_npy.exists()
    if has_emb:
        emb_sim = np.load(emb_npy)
        add_cols.append(pl.Series("emb_cos_sim", emb_sim.astype(np.float32, copy=False)))
        del emb_sim

    df = df.with_columns(add_cols)
    del lex_mat, sim_mat, add_cols
    gc.collect()

    _log_mem("Engineering tabular interactions & category calibrations...")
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

    if has_emb:
        df = df.with_columns((pl.col("pctr").fill_null(0.0) * pl.col("emb_cos_sim")).alias("pctr_x_emb_cos"))

    df = df.with_columns(
        pl.len().over("item_id").cast(pl.Float32).log1p().alias("log_item_impr_cnt"),
        pl.len().over("title_norm_hash").cast(pl.Float32).log1p().alias("log_title_impr_cnt"),
        pl.len().over("q_idx").cast(pl.Float32).log1p().alias("log_query_impr_cnt"),
        pl.len().over("category").cast(pl.Float32).log1p().alias("log_cat_impr_cnt"),
        pl.len().over("location_id").cast(pl.Float32).log1p().alias("log_loc_impr_cnt"),
        pl.len().over(["category", "location_id"]).cast(pl.Float32).log1p().alias("log_cat_loc_impr_cnt"),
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

    float64_cols = [name for name, dtype in df.schema.items() if dtype == pl.Float64]
    if float64_cols:
        df = df.with_columns([pl.col(c).cast(pl.Float32) for c in float64_cols])

    # Split train & test BEFORE within-search window ops so peak memory stays low
    df_tr = df.filter(pl.col("is_train") == 1).drop("is_train")
    df_te = df.filter(pl.col("is_train") == 0).drop(["is_train", "target"])
    del df
    gc.collect()

    # Save test temporarily while finishing train, or process test first (smaller)
    _te_tmp = work_dir / "_tmp_te_mid.parquet"
    df_te.write_parquet(_te_tmp)
    del df_te
    gc.collect()

    _log_mem("Computing within-search features for train...")
    df_tr = _add_within_search_features(df_tr, has_emb=has_emb)
    df_tr.write_parquet(train_pq)
    del df_tr
    gc.collect()

    _log_mem("Computing within-search features for test...")
    df_te = pl.read_parquet(_te_tmp)
    df_te = _add_within_search_features(df_te, has_emb=has_emb)
    df_te.write_parquet(test_pq)
    del df_te
    gc.collect()

    # Clean temporary files
    for p in (base_pq, texts_pkl, lex_npy, sim_npy, _te_tmp):
        if p.exists():
            p.unlink()

    _log_mem(f"Saved {train_pq} and {test_pq}")
    return train_pq, test_pq

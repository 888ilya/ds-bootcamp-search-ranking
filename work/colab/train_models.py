"""5-fold Leave-One-Day-Out OOF target encodings, multi-family ranker training, ensembling, and packing."""
from __future__ import annotations

import gc
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import polars as pl

from metrics import compute_group_bounds, compute_ndcg10, normalize_scores_by_search


def add_oof_target_encodings(
    df_tr: pl.DataFrame,
    df_te: pl.DataFrame,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """Compute leak-free Leave-One-Day-Out smoothed target encodings."""
    print("[OOF-TE] Computing Leave-One-Day-Out target encodings...")
    te_specs = [
        (["item_id"], "item", 20.0),
        (["title_norm_hash"], "title", 20.0),
        (["q_idx"], "query", 50.0),
        (["category"], "cat", 100.0),
        (["location_id"], "loc", 100.0),
        (["category", "location_id"], "cat_loc", 50.0),
    ]

    df_tr = df_tr.with_columns(
        (pl.col("target") > 0).cast(pl.Float32).alias("_y_pos"),
        (pl.col("target") == 3).cast(pl.Float32).alias("_y_cnt"),
        pl.col("target").cast(pl.Float32).alias("_y_gain"),
    )

    days = sorted(df_tr["day"].unique().to_list())
    oof_chunks: List[pl.DataFrame] = []

    def _fit_transform_te(src: pl.DataFrame, dst: pl.DataFrame) -> pl.DataFrame:
        g_pos = float(src["_y_pos"].mean())
        g_cnt = float(src["_y_cnt"].mean())
        g_gain = float(src["_y_gain"].mean())
        out = dst
        for keys, prefix, smooth in te_specs:
            agg = src.group_by(keys).agg(
                pl.len().cast(pl.Float32).alias("_n"),
                pl.col("_y_pos").sum().alias("_s_pos"),
                pl.col("_y_cnt").sum().alias("_s_cnt"),
                pl.col("_y_gain").sum().alias("_s_gain"),
            ).with_columns(
                ((pl.col("_s_pos") + smooth * g_pos) / (pl.col("_n") + smooth)).cast(pl.Float32).alias(f"te_{prefix}_pos"),
                ((pl.col("_s_cnt") + smooth * g_cnt) / (pl.col("_n") + smooth)).cast(pl.Float32).alias(f"te_{prefix}_cnt"),
                ((pl.col("_s_gain") + smooth * g_gain) / (pl.col("_n") + smooth)).cast(pl.Float32).alias(f"te_{prefix}_gain"),
                pl.col("_n").log1p().cast(pl.Float32).alias(f"te_{prefix}_tr_logn"),
            ).select(keys + [f"te_{prefix}_pos", f"te_{prefix}_cnt", f"te_{prefix}_gain", f"te_{prefix}_tr_logn"])

            out = out.join(agg, on=keys, how="left", maintain_order="left").with_columns(
                pl.col(f"te_{prefix}_pos").fill_null(g_pos),
                pl.col(f"te_{prefix}_cnt").fill_null(g_cnt),
                pl.col(f"te_{prefix}_gain").fill_null(g_gain),
                pl.col(f"te_{prefix}_tr_logn").fill_null(0.0),
            )
        return out

    for val_day in days:
        src = df_tr.filter(pl.col("day") != val_day)
        dst = df_tr.filter(pl.col("day") == val_day)
        oof_chunks.append(_fit_transform_te(src, dst))

    df_tr_out = pl.concat(oof_chunks).sort(["day", "search_id", "item_id"]).drop(["_y_pos", "_y_cnt", "_y_gain"])
    df_te_out = _fit_transform_te(df_tr, df_te).sort(["search_id", "item_id"])
    del oof_chunks, df_tr
    gc.collect()
    return df_tr_out, df_te_out


def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _prepare_arrays(
    df_tr: pl.DataFrame,
    df_te: pl.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], int]:
    meta_cols = {"search_id", "item_id", "day", "target", "q_idx", "title_norm_hash"}
    feat_cols = [c for c in df_tr.columns if c not in meta_cols]

    # Map category to contiguous 0..K-1 integer index
    cats = sorted(df_tr["category"].unique().to_list())
    cat_map = {c: i for i, c in enumerate(cats)}
    df_tr = df_tr.with_columns(pl.col("category").replace_strict(cat_map, default=-1).cast(pl.Int32))
    df_te = df_te.with_columns(pl.col("category").replace_strict(cat_map, default=-1).cast(pl.Int32))

    cat_idx = feat_cols.index("category")

    X_tr = df_tr.select(feat_cols).to_numpy().astype(np.float32, copy=False)
    X_te = df_te.select(feat_cols).to_numpy().astype(np.float32, copy=False)
    y_tr = df_tr["target"].to_numpy().astype(np.int32)
    days_tr = df_tr["day"].to_numpy().astype(np.int32)

    # Contiguous integer search codes (both df_tr and df_te are sorted by search_id)
    tr_sids = df_tr["search_id"].to_numpy()
    tr_change = np.empty(len(tr_sids), dtype=bool)
    tr_change[0] = False
    tr_change[1:] = tr_sids[1:] != tr_sids[:-1]
    search_codes_tr = np.cumsum(tr_change, dtype=np.int32)

    te_sids = df_te["search_id"].to_numpy()
    te_change = np.empty(len(te_sids), dtype=bool)
    te_change[0] = False
    te_change[1:] = te_sids[1:] != te_sids[:-1]
    search_codes_te = np.cumsum(te_change, dtype=np.int32)

    return X_tr, y_tr, days_tr, search_codes_tr, X_te, search_codes_te, feat_cols, cat_idx


def _group_sizes_from_codes(codes: np.ndarray) -> np.ndarray:
    starts, ends = compute_group_bounds(codes)
    return (ends - starts).astype(np.int32)


def train_lgb_lambdarank(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    days_tr: np.ndarray,
    sc_tr: np.ndarray,
    X_te: np.ndarray,
    cat_idx: int,
    work_dir: Path,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    import lightgbm as lgb

    oof_path = work_dir / "oof_lgb_lambdarank.npy"
    test_path = work_dir / "test_lgb_lambdarank.npy"
    if oof_path.exists() and test_path.exists():
        print("[LGB LambdaRank] Loading cached predictions.")
        return np.load(oof_path), np.load(test_path)

    oof = np.zeros(len(y_tr), dtype=np.float32)
    test_pred = np.zeros(len(X_te), dtype=np.float32)
    days = sorted(np.unique(days_tr).tolist())

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "label_gain": [0, 1, 2, 3],
        "lambdarank_truncation_level": 10,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 80,
        "colsample_bytree": 0.75,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "seed": seed,
        "verbose": -1,
    }

    for fold_day in days:
        val_mask = days_tr == fold_day
        tr_mask = ~val_mask

        dtrain = lgb.Dataset(
            X_tr[tr_mask],
            label=y_tr[tr_mask],
            group=_group_sizes_from_codes(sc_tr[tr_mask]),
            categorical_feature=[cat_idx],
            free_raw_data=True,
        )
        dval = lgb.Dataset(
            X_tr[val_mask],
            label=y_tr[val_mask],
            group=_group_sizes_from_codes(sc_tr[val_mask]),
            categorical_feature=[cat_idx],
            reference=dtrain,
            free_raw_data=True,
        )

        model = lgb.train(
            params,
            dtrain,
            num_boost_round=2500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(120, verbose=False), lgb.log_evaluation(200)],
        )

        oof[val_mask] = model.predict(X_tr[val_mask], num_iteration=model.best_iteration).astype(np.float32)
        test_pred += model.predict(X_te, num_iteration=model.best_iteration).astype(np.float32) / len(days)

        fold_ndcg = compute_ndcg10(sc_tr[val_mask], y_tr[val_mask], oof[val_mask])
        print(f"[LGB LambdaRank] Day {fold_day} | best_iter={model.best_iteration} | NDCG@10={fold_ndcg:.6f}")

        del dtrain, dval, model
        gc.collect()

    np.save(oof_path, oof)
    np.save(test_path, test_pred)
    return oof, test_pred


def train_lgb_pointwise_dual(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    days_tr: np.ndarray,
    sc_tr: np.ndarray,
    X_te: np.ndarray,
    cat_idx: int,
    work_dir: Path,
    seed: int = 101,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train dual binary LightGBM models for P(target>=1) and P(target==3) -> expected gain."""
    import lightgbm as lgb

    oof_path = work_dir / "oof_lgb_dual.npy"
    test_path = work_dir / "test_lgb_dual.npy"
    if oof_path.exists() and test_path.exists():
        print("[LGB Dual] Loading cached predictions.")
        return np.load(oof_path), np.load(test_path)

    days = sorted(np.unique(days_tr).tolist())
    oof_pos = np.zeros(len(y_tr), dtype=np.float32)
    test_pos = np.zeros(len(X_te), dtype=np.float32)
    oof_cnt = np.zeros(len(y_tr), dtype=np.float32)
    test_cnt = np.zeros(len(X_te), dtype=np.float32)

    base_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 100,
        "colsample_bytree": 0.75,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "verbose": -1,
    }

    y_pos = (y_tr > 0).astype(np.int32)
    y_cnt = (y_tr == 3).astype(np.int32)

    for task_name, y_bin, oof_arr, test_arr, s_off in [
        ("pos", y_pos, oof_pos, test_pos, 0),
        ("contact", y_cnt, oof_cnt, test_cnt, 17),
    ]:
        p = dict(base_params, seed=seed + s_off)
        if task_name == "contact":
            p["learning_rate"] = 0.04
            p["min_child_samples"] = 150
            p["num_leaves"] = 31

        for fold_day in days:
            val_mask = days_tr == fold_day
            tr_mask = ~val_mask

            dtrain = lgb.Dataset(X_tr[tr_mask], label=y_bin[tr_mask], categorical_feature=[cat_idx], free_raw_data=True)
            dval = lgb.Dataset(X_tr[val_mask], label=y_bin[val_mask], categorical_feature=[cat_idx], reference=dtrain, free_raw_data=True)

            model = lgb.train(
                p,
                dtrain,
                num_boost_round=2500,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(400)],
            )
            oof_arr[val_mask] = model.predict(X_tr[val_mask], num_iteration=model.best_iteration).astype(np.float32)
            test_arr += model.predict(X_te, num_iteration=model.best_iteration).astype(np.float32) / len(days)
            print(f"[LGB Dual:{task_name}] Day {fold_day} | best_iter={model.best_iteration}")
            del dtrain, dval, model
            gc.collect()

    # Tune contact weight alpha on OOF NDCG@10 (theoretical optimum ~2.0)
    best_alpha, best_score = 2.0, -1.0
    for alpha in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
        sc = compute_ndcg10(sc_tr, y_tr, oof_pos + alpha * oof_cnt)
        if sc > best_score:
            best_score, best_alpha = sc, alpha

    print(f"[LGB Dual] Best alpha={best_alpha} | OOF NDCG@10={best_score:.6f}")
    oof = (oof_pos + best_alpha * oof_cnt).astype(np.float32)
    test_pred = (test_pos + best_alpha * test_cnt).astype(np.float32)
    np.save(oof_path, oof)
    np.save(test_path, test_pred)
    return oof, test_pred


def train_catboost_ranker(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    days_tr: np.ndarray,
    sc_tr: np.ndarray,
    X_te: np.ndarray,
    sc_te: np.ndarray,
    cat_idx: int,
    work_dir: Path,
    seed: int = 202,
) -> Tuple[np.ndarray, np.ndarray]:
    from catboost import CatBoostRanker, Pool

    oof_path = work_dir / "oof_catboost.npy"
    test_path = work_dir / "test_catboost.npy"
    if oof_path.exists() and test_path.exists():
        print("[CatBoost] Loading cached predictions.")
        return np.load(oof_path), np.load(test_path)

    use_gpu = _has_cuda()
    oof = np.zeros(len(y_tr), dtype=np.float32)
    test_pred = np.zeros(len(X_te), dtype=np.float32)
    days = sorted(np.unique(days_tr).tolist())

    # Convert category column to int inside a copy or pass as float32 -> CatBoost requires int/str for cat_features
    # Passing category as numeric (we already have cat OOF-TE and cat calibrations) avoids CatBoost float-cat issues!
    test_pool = Pool(data=X_te, group_id=sc_te)

    for fold_day in days:
        val_mask = days_tr == fold_day
        tr_mask = ~val_mask

        tr_pool = Pool(data=X_tr[tr_mask], label=y_tr[tr_mask], group_id=sc_tr[tr_mask])
        val_pool = Pool(data=X_tr[val_mask], label=y_tr[val_mask], group_id=sc_tr[val_mask])

        params = dict(
            loss_function="QuerySoftMax",
            eval_metric="NDCG:top=10;type=Base",
            iterations=3000,
            learning_rate=0.06,
            depth=7,
            l2_leaf_reg=6.0,
            random_seed=seed + fold_day,
            task_type="GPU" if use_gpu else "CPU",
            early_stopping_rounds=150,
            verbose=300,
        )

        try:
            model = CatBoostRanker(**params)
            model.fit(tr_pool, eval_set=val_pool, use_best_model=True)
        except Exception as exc:
            print(f"[CatBoost] Retrying with QuerySoftMax eval_metric due to: {exc}")
            params["eval_metric"] = "QuerySoftMax"
            model = CatBoostRanker(**params)
            model.fit(tr_pool, eval_set=val_pool, use_best_model=True)

        oof[val_mask] = model.predict(val_pool).astype(np.float32)
        test_pred += model.predict(test_pool).astype(np.float32) / len(days)

        fold_ndcg = compute_ndcg10(sc_tr[val_mask], y_tr[val_mask], oof[val_mask])
        print(f"[CatBoost] Day {fold_day} | best_iter={model.get_best_iteration()} | NDCG@10={fold_ndcg:.6f}")

        del tr_pool, val_pool, model
        gc.collect()

    del test_pool
    gc.collect()
    np.save(oof_path, oof)
    np.save(test_path, test_pred)
    return oof, test_pred


def train_xgb_ranker(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    days_tr: np.ndarray,
    sc_tr: np.ndarray,
    X_te: np.ndarray,
    sc_te: np.ndarray,
    work_dir: Path,
    seed: int = 303,
) -> Tuple[np.ndarray, np.ndarray]:
    import xgboost as xgb

    oof_path = work_dir / "oof_xgb_ndcg.npy"
    test_path = work_dir / "test_xgb_ndcg.npy"
    if oof_path.exists() and test_path.exists():
        print("[XGBoost] Loading cached predictions.")
        return np.load(oof_path), np.load(test_path)

    use_gpu = _has_cuda()
    oof = np.zeros(len(y_tr), dtype=np.float32)
    test_pred = np.zeros(len(X_te), dtype=np.float32)
    days = sorted(np.unique(days_tr).tolist())

    dtest = xgb.DMatrix(X_te, qid=sc_te)

    for fold_day in days:
        val_mask = days_tr == fold_day
        tr_mask = ~val_mask

        dtrain = xgb.DMatrix(X_tr[tr_mask], label=y_tr[tr_mask], qid=sc_tr[tr_mask])
        dval = xgb.DMatrix(X_tr[val_mask], label=y_tr[val_mask], qid=sc_tr[val_mask])

        params = {
            "objective": "rank:ndcg",
            "eval_metric": "ndcg@10",
            "ndcg_exp_gain": False,
            "tree_method": "hist",
            "device": "cuda" if use_gpu else "cpu",
            "max_depth": 7,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.75,
            "min_child_weight": 50.0,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "seed": seed + fold_day,
        }

        model = xgb.train(
            params,
            dtrain,
            num_boost_round=2500,
            evals=[(dval, "val")],
            early_stopping_rounds=120,
            verbose_eval=250,
        )

        oof[val_mask] = model.predict(dval, iteration_range=(0, model.best_iteration + 1)).astype(np.float32)
        test_pred += model.predict(dtest, iteration_range=(0, model.best_iteration + 1)).astype(np.float32) / len(days)

        fold_ndcg = compute_ndcg10(sc_tr[val_mask], y_tr[val_mask], oof[val_mask])
        print(f"[XGBoost] Day {fold_day} | best_iter={model.best_iteration} | NDCG@10={fold_ndcg:.6f}")

        del dtrain, dval, model
        gc.collect()

    del dtest
    gc.collect()
    np.save(oof_path, oof)
    np.save(test_path, test_pred)
    return oof, test_pred


def blend_and_pack(
    models_oof: Dict[str, np.ndarray],
    models_test: Dict[str, np.ndarray],
    y_tr: np.ndarray,
    days_tr: np.ndarray,
    sc_tr: np.ndarray,
    sc_te: np.ndarray,
    df_te_keys: pl.DataFrame,
    data_dir: Path,
    work_dir: Path,
) -> Path:
    """Normalize per-search predictions, optimize blend weights on OOF NDCG@10, and pack submission."""
    names = list(models_oof.keys())
    print("\n================ OOF EVALUATION ================")
    for name in names:
        overall = compute_ndcg10(sc_tr, y_tr, models_oof[name])
        per_day = [
            compute_ndcg10(sc_tr[days_tr == d], y_tr[days_tr == d], models_oof[name][days_tr == d])
            for d in sorted(np.unique(days_tr))
        ]
        print(f"Model {name:16s}: OOF={overall:.6f} | by_day={[round(x, 5) for x in per_day]}")

    if len(names) == 1:
        final_test = models_test[names[0]].astype(np.float64)
    else:
        # Compare normalization modes ('zscore' vs 'rank')
        best_mode, best_weights, best_ndcg = "zscore", np.ones(len(names)) / len(names), -1.0
        rng = np.random.default_rng(42)

        for mode in ("zscore", "rank"):
            norm_oofs = np.column_stack([normalize_scores_by_search(sc_tr, models_oof[n], method=mode) for n in names])

            # Evaluate uniform weights + 150 Dirichlet samples + coordinate refinement
            candidates = [np.ones(len(names)) / len(names)]
            for _ in range(150):
                candidates.append(rng.dirichlet(np.ones(len(names))))

            local_best_w = candidates[0]
            local_best_s = -1.0
            for w in candidates:
                blend = norm_oofs @ w
                s = compute_ndcg10(sc_tr, y_tr, blend)
                if s > local_best_s:
                    local_best_s, local_best_w = s, w

            # Coordinate refinement around best weights
            w_cur = local_best_w.copy()
            for step in (0.08, 0.03, 0.01):
                improved = True
                while improved:
                    improved = False
                    for i in range(len(names)):
                        for delta in (-step, step):
                            w_try = w_cur.copy()
                            w_try[i] = max(0.0, w_try[i] + delta)
                            if w_try.sum() <= 0:
                                continue
                            w_try /= w_try.sum()
                            s = compute_ndcg10(sc_tr, y_tr, norm_oofs @ w_try)
                            if s > local_best_s + 1e-6:
                                local_best_s, local_best_w = s, w_try
                                w_cur = w_try
                                improved = True

            print(f"[Blend:{mode}] OOF NDCG@10={local_best_s:.6f} | weights={dict(zip(names, np.round(local_best_w, 4)))}")
            if local_best_s > best_ndcg:
                best_ndcg, best_weights, best_mode = local_best_s, local_best_w, mode

        print(f"\n[FINAL BLEND] mode={best_mode}, OOF NDCG@10={best_ndcg:.6f}")
        print(f"[FINAL WEIGHTS] {dict(zip(names, np.round(best_weights, 4)))}")

        norm_tests = np.column_stack([normalize_scores_by_search(sc_te, models_test[n], method=best_mode) for n in names])
        final_test = norm_tests @ best_weights

    # Write submission.csv in sample_submission.csv key order
    sub_csv = work_dir / "submission.csv"
    pred_df = df_te_keys.with_columns(pl.Series("score", final_test, dtype=pl.Float64))

    sample_keys = pl.read_csv(
        data_dir / "sample_submission.csv",
        columns=["search_id", "item_id"],
        schema_overrides={"search_id": pl.String, "item_id": pl.String},
    )
    aligned = sample_keys.join(pred_df, on=["search_id", "item_id"], how="left", maintain_order="left")
    if aligned["score"].is_null().any() or not np.isfinite(aligned["score"].to_numpy()).all():
        raise ValueError("Aligned submission contains NaN or non-finite scores!")

    aligned.write_csv(sub_csv)
    print(f"[Submit] Saved {sub_csv} ({len(aligned)} rows)")

    # Pack using original pack_submission.py
    packed_out = work_dir / "submission-top10.txt"
    if packed_out.exists():
        packed_out.unlink()

    pack_script = data_dir / "pack_submission.py"
    cmd = [
        sys.executable,
        str(pack_script),
        str(sub_csv),
        "--candidates",
        str(data_dir / "test.csv.gz"),
        "--output",
        str(packed_out),
    ]
    print("[Submit] Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return packed_out


def run_training_pipeline(
    data_dir: Path,
    work_dir: Path,
    train_pq: Path,
    test_pq: Path,
    models: Tuple[str, ...] = ("lgb_rank", "lgb_dual", "catboost", "xgboost"),
) -> Path:
    df_tr = pl.read_parquet(train_pq)
    df_te = pl.read_parquet(test_pq)

    df_tr, df_te = add_oof_target_encodings(df_tr, df_te)
    df_te_keys = df_te.select(["search_id", "item_id"])

    X_tr, y_tr, days_tr, sc_tr, X_te, sc_te, feat_cols, cat_idx = _prepare_arrays(df_tr, df_te)
    print(f"[Train] X_tr={X_tr.shape}, X_te={X_te.shape}, features={len(feat_cols)}")
    del df_tr, df_te
    gc.collect()

    models_oof: Dict[str, np.ndarray] = {}
    models_test: Dict[str, np.ndarray] = {}

    if "lgb_rank" in models:
        models_oof["lgb_rank"], models_test["lgb_rank"] = train_lgb_lambdarank(
            X_tr, y_tr, days_tr, sc_tr, X_te, cat_idx, work_dir
        )
    if "lgb_dual" in models:
        models_oof["lgb_dual"], models_test["lgb_dual"] = train_lgb_pointwise_dual(
            X_tr, y_tr, days_tr, sc_tr, X_te, cat_idx, work_dir
        )
    if "catboost" in models:
        models_oof["catboost"], models_test["catboost"] = train_catboost_ranker(
            X_tr, y_tr, days_tr, sc_tr, X_te, sc_te, cat_idx, work_dir
        )
    if "xgboost" in models:
        models_oof["xgboost"], models_test["xgboost"] = train_xgb_ranker(
            X_tr, y_tr, days_tr, sc_tr, X_te, sc_te, work_dir
        )

    return blend_and_pack(
        models_oof, models_test, y_tr, days_tr, sc_tr, sc_te, df_te_keys, data_dir, work_dir
    )

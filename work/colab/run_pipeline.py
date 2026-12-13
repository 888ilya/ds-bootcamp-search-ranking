"""End-to-end entrypoint for Google Colab or local execution."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from features import build_and_save_features
from train_models import run_training_pipeline

REQUIRED_FILES = ("train.csv.gz", "test.csv.gz", "sample_submission.csv", "pack_submission.py")


def find_data_dir(explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)

    candidates.extend([
        Path.cwd(),
        Path.cwd() / "DS Bootcamp Classic ML + LLM 27w1",
        Path("/content"),
        Path("/content/data"),
        Path("/content/DS Bootcamp Classic ML + LLM 27w1"),
    ])

    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        for pattern in ("train.csv.gz", "*/train.csv.gz", "*/*/train.csv.gz", "*/*/*/train.csv.gz"):
            for match in drive_root.glob(pattern):
                candidates.append(match.parent)

    for cand in candidates:
        if cand.exists() and all((cand / f).exists() for f in REQUIRED_FILES):
            return cand

    raise FileNotFoundError(
        "Could not locate dataset files (train.csv.gz, test.csv.gz, sample_submission.csv, pack_submission.py). "
        "Pass --data-dir /path/to/folder explicitly."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Ad Ranking Pipeline")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with train.csv.gz, test.csv.gz, etc.")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/work") if Path("/content").exists() else Path("work_out"))
    parser.add_argument("--no-gpu-emb", action="store_true", help="Disable GPU transformer embeddings")
    parser.add_argument("--emb-model", type=str, default="cointegrated/rubert-tiny2", help="HuggingFace bi-encoder model")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lgb_rank", "lgb_dual", "catboost", "xgboost"],
        choices=["lgb_rank", "lgb_dual", "catboost", "xgboost"],
    )
    args = parser.parse_args()

    t0 = time.time()
    data_dir = find_data_dir(args.data_dir)
    print(f"[Config] data_dir = {data_dir}")
    print(f"[Config] work_dir = {args.work_dir}")
    print(f"[Config] models   = {args.models}")

    train_pq, test_pq = build_and_save_features(
        data_dir=data_dir,
        work_dir=args.work_dir,
        use_gpu_emb=not args.no_gpu_emb,
        emb_model=args.emb_model,
    )
    packed_path = run_training_pipeline(
        data_dir=data_dir,
        work_dir=args.work_dir,
        train_pq=train_pq,
        test_pq=test_pq,
        models=tuple(args.models),
    )
    print(f"\n[DONE] Packed submission ready at: {packed_path} (total elapsed: {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()

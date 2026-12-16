"""Build a self-contained Google Colab .ipynb from the modular Python files."""
from __future__ import annotations

import json
from pathlib import Path

COLAB_DIR = Path(__file__).resolve().parent


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def main() -> None:
    modules = [
        "text_features.py",
        "metrics.py",
        "features.py",
        "train_models.py",
        "run_pipeline.py",
    ]

    cells = [
        md_cell(
            "# DS Bootcamp Classic ML + LLM — Ранжирование объявлений в поиске\n\n"
            "Самодостаточный воспроизводимый ноутбук: генерация признаков, обучение ансамбля ранжирующих моделей, "
            "локальная валидация по **NDCG@10** и упаковка итогового сабмита `submission-top10.txt`.\n\n"
            "## Краткое описание подхода\n"
            "- **Валидация (Leave-One-Day-Out, 5 фолдов по `day` 0–4):** каждая поисковая выдача целиком лежит в одном дне, "
            "поэтому разбиение по дням исключает утечки и честно проверяет перенос на будущие дни (сырой `day` из признаков удалён, "
            "target encoding по `item_id`, `title`, `query`, `category`, `location_id` считается строго OOF).\n"
            "- **Признаки:**\n"
            "  - калибровка `pctr`, цены и возраста объявления внутри `category` и `(category, location_id)`;\n"
            "  - внутригрупповые (по `search_id`) разности, z-score, отношения и ранги — ключевой сигнал для переранжирования;\n"
            "  - текстовое и семантическое сходство `query` ↔ `title`: нормализация `ё→е`, очистка `[скрыто]`, стемминг (префиксы 4 символов), "
            "совпадение и конфликты чисел/латиницы (бренды, размеры, модели), BM25, TF-IDF (word + char_wb), TruncatedSVD и GPU-эмбеддинги `cointegrated/rubert-tiny2`.\n"
            "- **Модели и ансамбль:** `LightGBM (lambdarank)` + `LightGBM Dual-Pointwise (P(target≥1) + α·P(target=3))` + "
            "`CatBoostRanker (QuerySoftMax)` + `XGBoost (rank:ndcg, ndcg_exp_gain=False)` с нормировкой скоров внутри выдачи и подбором весов по OOF NDCG@10.\n\n"
            "## Инструкция по запуску\n"
            "1. В Google Colab подключите GPU: **Среда выполнения → Сменить среду выполнения → T4 GPU** (опционально, ускоряет эмбеддинги, CatBoost и XGBoost).\n"
            "2. Положите файлы `train.csv.gz`, `test.csv.gz`, `sample_submission.csv`, `pack_submission.py` в папку на **Google Диске** (или загрузите в `/content/`).\n"
            "3. При необходимости поправьте `USE_GOOGLE_DRIVE` / `DATA_DIR` в ячейке настроек и нажмите **Среда выполнения → Выполнить всё**.\n"
            "4. На выходе будут созданы `submission.csv` и упакованный `submission-top10.txt` в `WORK_DIR`.\n\n"
            "> Пайплайн кэширует фичи и предсказания каждой модели в `WORK_DIR` — при обрыве сессии повторный запуск продолжится с сохранённого шага."
        ),
        code_cell(
            "!nvidia-smi || true\n"
            "!free -h\n"
            "!pip -q install catboost\n"
        ),
        code_cell(
            "# Быстрая конфигурация (~10-15 мин на T4 GPU) для скорого первого сабмита.\n"
            "# Для максимального скора (v2) можно поставить USE_GPU_EMB = True и добавить 'lgb_rank', 'lgb_dual'.\n"
            "USE_GOOGLE_DRIVE = True          # True — искать данные на Google Диске и сохранять чекпоинты туда же\n"
            "DATA_DIR = None                  # Можно указать путь вручную, например '/content/drive/MyDrive/bootcamp'\n"
            "USE_GPU_EMB = False              # False = быстрые BM25 + TF-IDF + SVD без долгого прогона BERT\n"
            "EMB_MODEL = 'cointegrated/rubert-tiny2'\n"
            "MODELS = ['xgboost', 'catboost'] # Оба обучаются на T4 GPU за ~8-12 минут\n\n"
            "from pathlib import Path\n"
            "if USE_GOOGLE_DRIVE:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "    WORK_DIR = Path('/content/drive/MyDrive/ds_bootcamp_work')\n"
            "else:\n"
            "    WORK_DIR = Path('/content/work')\n"
            "WORK_DIR.mkdir(parents=True, exist_ok=True)\n"
            "print('WORK_DIR:', WORK_DIR)\n\n"
            "# Мгновенная проверка, что файлы задания доступны\n"
            "req = ('train.csv.gz', 'test.csv.gz', 'sample_submission.csv', 'pack_submission.py')\n"
            "cands = [Path(DATA_DIR)] if DATA_DIR else []\n"
            "cands += [Path('/content'), Path('/content/data'), Path('/content/DS Bootcamp Classic ML + LLM 27w1')]\n"
            "if Path('/content/drive/MyDrive').exists():\n"
            "    for pat in ('train.csv.gz', '*/train.csv.gz', '*/*/train.csv.gz', '*/*/*/train.csv.gz'):\n"
            "        cands.extend(p.parent for p in Path('/content/drive/MyDrive').glob(pat))\n"
            "found = next((c for c in cands if c.exists() and all((c / f).exists() for f in req)), None)\n"
            "assert found is not None, (\n"
            "    'Файлы задания не найдены! Положи train.csv.gz, test.csv.gz, sample_submission.csv и '\n"
            "    'pack_submission.py в одну папку на Google Диске (или в /content/) и перезапусти ячейку.'\n"
            ")\n"
            "DATA_DIR = str(found)\n"
            "print('Найдены данные DATA_DIR:', DATA_DIR)\n"
        ),
    ]

    for mod in modules:
        src = (COLAB_DIR / mod).read_text(encoding="utf-8")
        cells.append(code_cell(f"%%writefile {mod}\n{src}"))

    cells.append(
        code_cell(
            "import os, subprocess, sys\n\n"
            "cmd = [\n"
            "    sys.executable, '-u', 'run_pipeline.py',\n"
            "    '--work-dir', str(WORK_DIR),\n"
            "    '--emb-model', EMB_MODEL,\n"
            "    '--models', *MODELS,\n"
            "]\n"
            "if DATA_DIR is not None:\n"
            "    cmd.extend(['--data-dir', str(DATA_DIR)])\n"
            "if not USE_GPU_EMB:\n"
            "    cmd.append('--no-gpu-emb')\n\n"
            "print('Running:', ' '.join(cmd), flush=True)\n"
            "env = dict(os.environ, PYTHONUNBUFFERED='1')\n"
            "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)\n"
            "assert proc.stdout is not None\n"
            "for line in proc.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "rc = proc.wait()\n"
            "if rc != 0:\n"
            "    raise RuntimeError(f'run_pipeline.py failed with exit code {rc}')\n"
        )
    )

    cells.append(
        code_cell(
            "packed_file = WORK_DIR / 'submission-top10.txt'\n"
            "assert packed_file.exists(), f'Не найден {packed_file}'\n"
            "lines = packed_file.read_text(encoding='ascii').splitlines()\n"
            "print('Header:', lines[0])\n"
            "print('Test SHA256:', lines[1])\n"
            "print('Encoded length:', len(lines[2]), 'chars')\n"
            "print('File size:', packed_file.stat().st_size, 'bytes')\n\n"
            "from google.colab import files\n"
            "files.download(str(packed_file))\n"
        )
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": cells,
    }

    out_path = COLAB_DIR / "avito_ranking_colab.ipynb"
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

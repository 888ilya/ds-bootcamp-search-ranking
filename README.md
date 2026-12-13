# DS Bootcamp Classic ML + LLM — Ранжирование объявлений в поиске

Решение задачи ранжирования объявлений в поисковой выдаче (метрика — средний **NDCG@10** по выдачам с действием: `target = 1` за открытие карточки, `target = 3` за контакт).

## Структура репозитория

- `work/colab/avito_ranking_colab.ipynb` — самодостаточный ноутбук для запуска в **Google Colab** (содержит весь код и инструкции).
- `work/colab/run_pipeline.py` — точка входа CLI для полного цикла: генерация признаков → обучение → ансамблирование → упаковка сабмита.
- `work/colab/features.py` — построение табличных, калибровочных и внутривыдачных (`search_id`) признаков на Polars.
- `work/colab/text_features.py` — лексическое и семантическое сходство `query` ↔ `title` (нормализация `ё→е`, `[скрыто]`, 4-символьные стемы, совпадения/конфликты чисел и латиницы, BM25, TF-IDF word & char_wb, TruncatedSVD, GPU-эмбеддинги `cointegrated/rubert-tiny2`).
- `work/colab/train_models.py` — 5-фолдовая валидация **Leave-One-Day-Out** по `day` (0–4), строгий OOF target encoding, обучение 4 моделей (`LightGBM lambdarank`, `LightGBM Dual-Pointwise`, `CatBoostRanker QuerySoftMax`, `XGBoost rank:ndcg`), подбор весов ансамбля по OOF NDCG@10 и вызов `pack_submission.py`.
- `work/colab/metrics.py` — расчёт `NDCG@10` с tie-breaking по возрастанию `item_id` и внутривыдачная нормировка скоров.
- `work/colab/build_notebook.py`, `work/colab/verify_local.py` — генератор ноутбука из модулей и локальная проверка синтаксиса/логики.
- `work/eda_*.py`, `work/check_texts.py` — скрипты разведочного анализа данных (EDA).
- `requirements.txt` — зависимости для локального запуска.

## Краткое описание подхода

1. **Валидация без утечек:** каждая выдача `search_id` целиком лежит в одном дне (`0..4` в train, `8..12` в test), поэтому используется 5-фолдовая схема **Leave-One-Day-Out**. Признак `day` исключён из обучения, а сглаженный target encoding (`item_id`, `title`, `query`, `category`, `location_id`) считается строго OOF внутри фолдов.
2. **Признаки:**
   - калибровка `pctr`, `price`, `item_age_days` внутри `category` и `(category, location_id)` (устраняет разброс масштабов `pctr` между категориями);
   - внутригрупповые (по `search_id`) разности, z-score, отношения и ранги;
   - текстовое и семантическое сходство `query` и `title` (лексика + BM25 + TF-IDF/SVD + опционально `rubert-tiny2`).
3. **Ансамбль:** объединение listwise/pairwise моделей (`LightGBM lambdarank`, `CatBoost QuerySoftMax`, `XGBoost rank:ndcg` с линейным gain `ndcg_exp_gain=False`) и dual-pointwise модели ($P(\text{target}\ge 1) + \alpha \cdot P(\text{target}=3)$) с нормировкой скоров внутри `search_id`.

## Инструкция по запуску

### Вариант 1: Google Colab (рекомендуется)
1. Откройте `work/colab/avito_ranking_colab.ipynb` в Google Colab и подключите GPU (**Среда выполнения → Сменить среду выполнения → T4 GPU**).
2. Поместите 4 исходных файла данных (`train.csv.gz`, `test.csv.gz`, `sample_submission.csv`, `pack_submission.py`) в папку на Google Диске или в `/content/`.
3. Нажмите **Среда выполнения → Выполнить всё**. Итоговые `submission.csv` и `submission-top10.txt` сохранятся в `WORK_DIR`.

### Вариант 2: Локальный запуск
```bash
pip install -r requirements.txt
python work/colab/run_pipeline.py --data-dir "DS Bootcamp Classic ML + LLM 27w1" --work-dir work_out
```
По завершении в `work_out/` будут сформированы `submission.csv` и упакованный `submission-top10.txt`.

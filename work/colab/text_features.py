"""Fast, leak-free query-title text, IR (BM25 / TF-IDF / SVD), and optional GPU embedding features."""
from __future__ import annotations

import gc
import math
import re
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

TOKEN_RE = re.compile(r"[a-zа-я0-9]+")
NUM_RE = re.compile(r"\d+")
LATIN_RE = re.compile(r"[a-z][a-z0-9]*")
HIDDEN_TOKEN = "[скрыто]"


def normalize_text(text: str) -> str:
    if not text:
        return ""
    return text.replace(HIDDEN_TOKEN, " ").lower().replace("ё", "е").strip()


def tokenize(norm_text: str) -> List[str]:
    if not norm_text:
        return []
    return TOKEN_RE.findall(norm_text)


def stem4_tokens(tokens: List[str]) -> List[str]:
    return [t[:4] if len(t) > 4 else t for t in tokens]


def extract_pair_lexical_features(
    unique_queries: List[str],
    unique_titles: List[str],
    q_idx: np.ndarray,
    t_idx: np.ndarray,
    idf_map: Dict[str, float] | None = None,
    avg_title_len: float = 5.0,
) -> Tuple[np.ndarray, List[str]]:
    """Compute lexical, Russian stem4, number/latin conflict, and BM25 features for (q_idx, t_idx) pairs.

    Deduplicates (q_idx, t_idx) internally so identical query-title pairs are computed once.
    """
    n_q = len(unique_queries)
    n_t = len(unique_titles)

    # Precompute query representations
    q_norm = [""] * n_q
    q_has_hidden = np.zeros(n_q, dtype=np.float32)
    q_toks: List[List[str]] = [[] for _ in range(n_q)]
    q_tok_sets: List[set[str]] = [set() for _ in range(n_q)]
    q_stem_sets: List[set[str]] = [set() for _ in range(n_q)]
    q_bigrams: List[set[Tuple[str, str]]] = [set() for _ in range(n_q)]
    q_nums: List[set[str]] = [set() for _ in range(n_q)]
    q_latins: List[set[str]] = [set() for _ in range(n_q)]
    q_len = np.zeros(n_q, dtype=np.float32)

    for i, raw in enumerate(unique_queries):
        if HIDDEN_TOKEN in raw:
            q_has_hidden[i] = 1.0
        nt = normalize_text(raw)
        q_norm[i] = nt
        q_len[i] = float(len(nt))
        toks = tokenize(nt)
        q_toks[i] = toks
        q_tok_sets[i] = set(toks)
        q_stem_sets[i] = set(stem4_tokens(toks))
        if len(toks) >= 2:
            q_bigrams[i] = set(zip(toks[:-1], toks[1:]))
        q_nums[i] = set(NUM_RE.findall(nt))
        q_latins[i] = set(LATIN_RE.findall(nt))

    # Precompute title representations
    t_norm = [""] * n_t
    t_has_hidden = np.zeros(n_t, dtype=np.float32)
    t_missing = np.zeros(n_t, dtype=np.float32)
    t_toks: List[List[str]] = [[] for _ in range(n_t)]
    t_tok_sets: List[set[str]] = [set() for _ in range(n_t)]
    t_stem_sets: List[set[str]] = [set() for _ in range(n_t)]
    t_bigrams: List[set[Tuple[str, str]]] = [set() for _ in range(n_t)]
    t_nums: List[set[str]] = [set() for _ in range(n_t)]
    t_latins: List[set[str]] = [set() for _ in range(n_t)]
    t_len = np.zeros(n_t, dtype=np.float32)
    t_upper_ratio = np.zeros(n_t, dtype=np.float32)

    # Build corpus IDF from unique titles if not provided
    if idf_map is None:
        df_counter: Counter[str] = Counter()
        total_len = 0
        for i, raw in enumerate(unique_titles):
            if not raw:
                t_missing[i] = 1.0
            if HIDDEN_TOKEN in raw:
                t_has_hidden[i] = 1.0
            if raw:
                n_up = sum(1 for c in raw if c.isupper())
                t_upper_ratio[i] = n_up / max(len(raw), 1)
            nt = normalize_text(raw)
            t_norm[i] = nt
            t_len[i] = float(len(nt))
            toks = tokenize(nt)
            t_toks[i] = toks
            total_len += len(toks)
            tset = set(toks)
            t_tok_sets[i] = tset
            for tok in tset:
                df_counter[tok] += 1
            t_stem_sets[i] = set(stem4_tokens(toks))
            if len(toks) >= 2:
                t_bigrams[i] = set(zip(toks[:-1], toks[1:]))
            t_nums[i] = set(NUM_RE.findall(nt))
            t_latins[i] = set(LATIN_RE.findall(nt))
        avg_title_len = max(total_len / max(n_t, 1), 1.0)
        idf_map = {
            tok: math.log((n_t - df + 0.5) / (df + 0.5) + 1.0)
            for tok, df in df_counter.items()
        }
        del df_counter
    else:
        for i, raw in enumerate(unique_titles):
            if not raw:
                t_missing[i] = 1.0
            if HIDDEN_TOKEN in raw:
                t_has_hidden[i] = 1.0
            if raw:
                n_up = sum(1 for c in raw if c.isupper())
                t_upper_ratio[i] = n_up / max(len(raw), 1)
            nt = normalize_text(raw)
            t_norm[i] = nt
            t_len[i] = float(len(nt))
            toks = tokenize(nt)
            t_toks[i] = toks
            t_tok_sets[i] = set(toks)
            t_stem_sets[i] = set(stem4_tokens(toks))
            if len(toks) >= 2:
                t_bigrams[i] = set(zip(toks[:-1], toks[1:]))
            t_nums[i] = set(NUM_RE.findall(nt))
            t_latins[i] = set(LATIN_RE.findall(nt))

    feat_names = [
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
    n_feats = len(feat_names)

    # Deduplicate (q_idx, t_idx) pairs using 64-bit composite keys
    pair_keys = q_idx.astype(np.int64) * (n_t + 1) + t_idx.astype(np.int64)
    uniq_keys, inv = np.unique(pair_keys, return_inverse=True)
    u_q = (uniq_keys // (n_t + 1)).astype(np.int32)
    u_t = (uniq_keys % (n_t + 1)).astype(np.int32)
    n_pairs = len(uniq_keys)

    out_u = np.zeros((n_pairs, n_feats), dtype=np.float32)
    k1 = 1.2
    b_bm25 = 0.75

    for p in range(n_pairs):
        qi = int(u_q[p])
        ti = int(u_t[p])

        qn = q_norm[qi]
        tn = t_norm[ti]
        ql = q_len[qi]
        tl = t_len[ti]
        qt = q_toks[qi]
        tt = t_toks[ti]
        qnw = len(qt)
        tnw = len(tt)

        out_u[p, 0] = ql
        out_u[p, 1] = tl
        out_u[p, 2] = tl / (ql + 1.0)
        out_u[p, 3] = float(qnw)
        out_u[p, 4] = float(tnw)
        out_u[p, 5] = tnw / (qnw + 1.0)
        out_u[p, 6] = q_has_hidden[qi]
        out_u[p, 7] = t_has_hidden[ti]
        out_u[p, 8] = t_missing[ti]
        out_u[p, 9] = t_upper_ratio[ti]

        if qn and tn:
            out_u[p, 10] = 1.0 if qn == tn else 0.0
            out_u[p, 11] = 1.0 if qn in tn else 0.0
            out_u[p, 12] = 1.0 if tn in qn else 0.0

        qs = q_tok_sets[qi]
        ts = t_tok_sets[ti]
        if qnw > 0 and tnw > 0:
            out_u[p, 13] = 1.0 if qt[0] in ts else 0.0
            out_u[p, 14] = 1.0 if qt[-1] in ts else 0.0
            inter_tok = len(qs & ts)
            union_tok = len(qs | ts)
            out_u[p, 15] = inter_tok / qnw
            out_u[p, 16] = inter_tok / tnw
            out_u[p, 17] = inter_tok / union_tok if union_tok else 0.0

            qst = q_stem_sets[qi]
            tst = t_stem_sets[ti]
            inter_st = len(qst & tst)
            union_st = len(qst | tst)
            out_u[p, 18] = inter_st / len(qst)
            out_u[p, 19] = inter_st / len(tst)
            out_u[p, 20] = inter_st / union_st if union_st else 0.0

            qb = q_bigrams[qi]
            if qb:
                out_u[p, 21] = len(qb & t_bigrams[ti]) / len(qb)

            # Ordered token subsequence match ratio
            pos = 0
            matched_ord = 0
            for w in qt:
                while pos < tnw and tt[pos] != w:
                    pos += 1
                if pos < tnw:
                    matched_ord += 1
                    pos += 1
            out_u[p, 22] = matched_ord / qnw

            # BM25 score of query against title
            tf_t = Counter(tt)
            denom_norm = k1 * (1.0 - b_bm25 + b_bm25 * (tnw / avg_title_len))
            bm25 = 0.0
            for w in qs:
                tf = tf_t.get(w, 0)
                if tf > 0:
                    idf = idf_map.get(w, 1.0)
                    bm25 += idf * (tf * (k1 + 1.0)) / (tf + denom_norm)
            out_u[p, 31] = bm25

        qnum = q_nums[qi]
        tnum = t_nums[ti]
        out_u[p, 23] = float(len(qnum))
        out_u[p, 24] = float(len(tnum))
        if qnum:
            num_inter = len(qnum & tnum)
            out_u[p, 25] = num_inter / len(qnum)
            if tnum and num_inter < len(qnum):
                out_u[p, 26] = 1.0

        qlat = q_latins[qi]
        tlat = t_latins[ti]
        out_u[p, 27] = float(len(qlat))
        out_u[p, 28] = float(len(tlat))
        if qlat:
            lat_inter = len(qlat & tlat)
            out_u[p, 29] = lat_inter / len(qlat)
            if tlat and lat_inter < len(qlat):
                out_u[p, 30] = 1.0

    result = out_u[inv]
    del out_u, uniq_keys, inv, pair_keys
    gc.collect()
    return result, feat_names


def compute_tfidf_svd_similarities(
    unique_queries: List[str],
    unique_titles: List[str],
    q_idx: np.ndarray,
    t_idx: np.ndarray,
    svd_dims: int = 48,
    chunk_size: int = 400_000,
) -> Tuple[np.ndarray, List[str]]:
    """Compute word TF-IDF cosine, char_wb TF-IDF cosine, and TruncatedSVD semantic cosine."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    q_clean = [normalize_text(s) for s in unique_queries]
    t_clean = [normalize_text(s) for s in unique_titles]
    corpus = q_clean + t_clean

    # 1. Word-level TF-IDF cosine
    vec_w = TfidfVectorizer(
        token_pattern=r"[a-zа-я0-9]+",
        ngram_range=(1, 2),
        min_df=2,
        max_features=250_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vec_w.fit(corpus)
    Q_w = vec_w.transform(q_clean)
    T_w = vec_w.transform(t_clean)
    del vec_w

    n = len(q_idx)
    sim_word = np.zeros(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dots = Q_w[q_idx[start:end]].multiply(T_w[t_idx[start:end]]).sum(axis=1)
        sim_word[start:end] = np.asarray(dots, dtype=np.float32).ravel()
    del Q_w, T_w
    gc.collect()

    # 2. Char-ngram TF-IDF cosine (handles Russian morphology & typos) + SVD semantic cosine
    vec_c = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=150_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vec_c.fit(corpus)
    Q_c = vec_c.transform(q_clean)
    T_c = vec_c.transform(t_clean)
    del vec_c, corpus
    gc.collect()

    sim_char = np.zeros(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dots = Q_c[q_idx[start:end]].multiply(T_c[t_idx[start:end]]).sum(axis=1)
        sim_char[start:end] = np.asarray(dots, dtype=np.float32).ravel()

    # Fit TruncatedSVD on a combined sample of queries + titles for latent similarity
    rng = np.random.default_rng(42)
    sample_t_idx = rng.choice(len(t_clean), size=min(250_000, len(t_clean)), replace=False)
    from scipy.sparse import vstack
    svd_fit_mat = vstack([Q_c, T_c[sample_t_idx]])
    svd = TruncatedSVD(n_components=svd_dims, random_state=42)
    svd.fit(svd_fit_mat)
    del svd_fit_mat

    Q_svd = normalize(svd.transform(Q_c).astype(np.float32), copy=False)
    T_svd = normalize(svd.transform(T_c).astype(np.float32), copy=False)
    del Q_c, T_c, svd
    gc.collect()

    sim_svd = np.zeros(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim_svd[start:end] = np.sum(Q_svd[q_idx[start:end]] * T_svd[t_idx[start:end]], axis=1)
    del Q_svd, T_svd
    gc.collect()

    out = np.column_stack([sim_word, sim_char, sim_svd])
    return out, ["tfidf_word_cos", "tfidf_char_cos", "svd_char_cos"]


def compute_gpu_embeddings_similarity(
    unique_queries: List[str],
    unique_titles: List[str],
    q_idx: np.ndarray,
    t_idx: np.ndarray,
    model_name: str = "cointegrated/rubert-tiny2",
    batch_size: int = 1024,
    max_length: int = 32,
) -> np.ndarray | None:
    """Compute dense bi-encoder cosine similarity using GPU if CUDA is available."""
    import torch

    if not torch.cuda.is_available():
        print("[GPU Emb] CUDA not available, skipping dense transformer embeddings.")
        return None

    from transformers import AutoModel, AutoTokenizer

    print(f"[GPU Emb] Loading {model_name} on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).cuda().eval()
    use_fp16 = True

    def encode_texts(texts: List[str], prefix: str = "") -> np.ndarray:
        """Encode unique strings sorted by length with optional prefix (e.g., E5)."""
        n_texts = len(texts)
        order = sorted(range(n_texts), key=lambda i: len(texts[i]))
        ordered_texts = [prefix + (texts[i] if texts[i] else " ") for i in order]

        embs = np.empty((n_texts, model.config.hidden_size), dtype=np.float16)
        with torch.inference_mode():
            for start in range(0, n_texts, batch_size):
                batch = ordered_texts[start:start + batch_size]
                enc = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    out = model(**enc)
                    mask = enc["attention_mask"].unsqueeze(-1).to(out.last_hidden_state.dtype)
                    pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                embs[order[start:start + len(batch)]] = pooled.half().cpu().numpy()
        return embs

    q_clean = [s.replace(HIDDEN_TOKEN, " ").strip() for s in unique_queries]
    t_clean = [s.replace(HIDDEN_TOKEN, " ").strip() for s in unique_titles]

    is_e5 = "e5" in model_name.lower()
    q_emb = encode_texts(q_clean, prefix="query: " if is_e5 else "")
    del q_clean

    # Process titles in chunks of 500k unique titles so t_emb stays ~312 MB in RAM
    n = len(q_idx)
    sim = np.zeros(n, dtype=np.float32)
    n_t = len(t_clean)
    t_order = np.argsort(t_idx, kind="mergesort")
    t_sorted = t_idx[t_order]

    title_block = 500_000
    pair_chunk = 250_000
    t_prefix = "passage: " if is_e5 else ""

    for t_start in range(0, n_t, title_block):
        t_end = min(t_start + title_block, n_t)
        print(f"[GPU Emb] Encoding titles {t_start:,}..{t_end:,} / {n_t:,}...")
        t_emb_block = encode_texts(t_clean[t_start:t_end], prefix=t_prefix)

        lo = int(np.searchsorted(t_sorted, t_start, side="left"))
        hi = int(np.searchsorted(t_sorted, t_end, side="left"))
        if hi > lo:
            row_ids = t_order[lo:hi]
            local_t = t_sorted[lo:hi] - t_start
            local_q = q_idx[row_ids]
            for s in range(0, len(row_ids), pair_chunk):
                e = min(s + pair_chunk, len(row_ids))
                qe = q_emb[local_q[s:e]].astype(np.float32)
                te = t_emb_block[local_t[s:e]].astype(np.float32)
                sim[row_ids[s:e]] = np.sum(qe * te, axis=1)

        del t_emb_block
        gc.collect()

    del q_emb, t_clean, t_order, t_sorted, model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    return sim

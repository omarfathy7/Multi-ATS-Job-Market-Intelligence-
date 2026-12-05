"""Skill PMI co-occurrence, SVD+KMeans clustering, and hybrid BM25/TF-IDF/LSA retrieval."""

from __future__ import annotations

import collections
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import Normalizer

from job_intel.config import AppSettings, get_logger, get_settings
from job_intel.data.cleaning import canonicalize_skills_list

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_+#]+")


def _split_json_skills(raw_js: str) -> list[str]:
    if not raw_js:
        return []
    try:
        parsed = json.loads(raw_js)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def compute_skill_cooccurrence(
    clean_df: pd.DataFrame,
    *,
    top_vocab: int = 350,
    min_pair_count: int = 25,
    top_partners: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Compute PMI and co-occurrence counts across canonical posting skill lists."""
    skill_lists = [
        _split_json_skills(js)
        for js in clean_df.loc[clean_df["skills_count"] >= 2, "skills_clean_json"]
    ]
    n_docs = len(skill_lists)
    if n_docs == 0:
        return {}

    counts: collections.Counter[str] = collections.Counter()
    for items in skill_lists:
        for sk in items:
            counts[sk] += 1

    tracked = {sk for sk, _ in counts.most_common(top_vocab)}
    pair_counts: collections.Counter[tuple[str, str]] = collections.Counter()

    for items in skill_lists:
        present = sorted({sk for sk in items if sk in tracked})
        for i in range(len(present)):
            a = present[i]
            for j in range(i + 1, len(present)):
                pair_counts[(a, present[j])] += 1

    neighbors: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for (a, b), c_ab in pair_counts.items():
        if c_ab < min_pair_count:
            continue
        p_ab = c_ab / n_docs
        p_a = counts[a] / n_docs
        p_b = counts[b] / n_docs
        lift = p_ab / (p_a * p_b)
        if lift <= 1.0:
            continue
        pmi = math.log2(lift)
        neighbors[a].append(
            {"partner": b, "co_count": int(c_ab), "pmi": round(pmi, 3), "lift": round(lift, 2)}
        )
        neighbors[b].append(
            {"partner": a, "co_count": int(c_ab), "pmi": round(pmi, 3), "lift": round(lift, 2)}
        )

    return {
        sk: sorted(plist, key=lambda x: (-x["pmi"], -x["co_count"]))[:top_partners]
        for sk, plist in neighbors.items()
    }


def cluster_skill_profiles(
    clean_df: pd.DataFrame,
    *,
    min_df: int = 30,
    k_candidates: list[int] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Cluster skill-tagged postings with Count/TF-IDF -> SVD(30) -> KMeans."""
    if k_candidates is None:
        k_candidates = [8, 10, 12, 14, 16]

    tagged = clean_df[clean_df["skills_count"] >= 2].copy().reset_index(drop=True)
    if len(tagged) < 50:
        return {
            "selected_algorithm": "kmeans",
            "selected_k": 0,
            "silhouette_scores": {},
            "clusters": [],
        }

    tokenized_docs = [_split_json_skills(js) for js in tagged["skills_clean_json"]]
    vec = CountVectorizer(
        analyzer=lambda items: items,
        lowercase=False,
        min_df=min_df,
        binary=True,
    )
    X_bin = vec.fit_transform(tokenized_docs)
    vocab_names = np.array(vec.get_feature_names_out())

    n_svd = min(30, max(2, X_bin.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_svd, random_state=random_state)
    norm = Normalizer(copy=False)
    X_emb = norm.fit_transform(svd.fit_transform(X_bin))

    # Fixed sample for fast, reproducible Silhouette model selection
    sample_n = min(8000, len(tagged))
    rng = np.random.default_rng(random_state)
    sample_idx = rng.choice(len(tagged), size=sample_n, replace=False)

    sil_scores: dict[int, float] = {}
    fitted_models: dict[int, KMeans] = {}
    for k in k_candidates:
        if k >= len(tagged):
            continue
        km = KMeans(n_clusters=k, random_state=random_state, n_init=5)
        labels = km.fit_predict(X_emb)
        sil = float(silhouette_score(X_emb[sample_idx], labels[sample_idx], metric="cosine"))
        sil_scores[int(k)] = round(sil, 4)
        fitted_models[int(k)] = km
        logger.info("Skill clustering k=%d -> cosine silhouette=%.4f", k, sil)

    best_k = max(sil_scores, key=lambda k: sil_scores[k])
    best_labels = fitted_models[best_k].labels_
    tagged["cluster_id"] = best_labels

    clusters_summary: list[dict[str, Any]] = []
    for cid in range(best_k):
        mask = best_labels == cid
        c_size = int(mask.sum())
        if c_size == 0:
            continue
        skill_freq = np.asarray(X_bin[mask].sum(axis=0)).ravel()
        top_idx = np.argsort(skill_freq)[::-1][:8]
        top_skills = [
            {
                "skill": str(vocab_names[i]),
                "share_pct": round(float(skill_freq[i] / c_size * 100), 1),
            }
            for i in top_idx
            if skill_freq[i] > 0
        ]
        sub = tagged[mask]
        sal_sub = sub.loc[sub["is_clean_usd_salary"], "annual_usd_clean"]
        med_usd = round(float(sal_sub.median()), 0) if len(sal_sub) >= 15 else None
        top_wm = (
            str(sub["work_model_clean"].dropna().mode().iloc[0])
            if sub["work_model_clean"].notna().any()
            else "Unspecified"
        )
        top_titles = [str(t) for t in sub["title"].value_counts().head(4).index.tolist()]
        label_name = " / ".join(s["skill"] for s in top_skills[:3])
        clusters_summary.append(
            {
                "cluster_id": int(cid),
                "label": label_name,
                "size": c_size,
                "share_pct": round(float(c_size / len(tagged) * 100), 2),
                "median_annual_usd": med_usd,
                "salary_sample_count": int(len(sal_sub)),
                "dominant_work_model": top_wm,
                "top_skills": top_skills,
                "sample_titles": top_titles,
            }
        )

    clusters_summary.sort(key=lambda x: -x["size"])
    return {
        "tagged_postings_clustered": int(len(tagged)),
        "vocabulary_size": int(len(vocab_names)),
        "svd_components": int(n_svd),
        "selected_algorithm": "kmeans",
        "selected_k": int(best_k),
        "silhouette_scores": sil_scores,
        "clusters": clusters_summary,
    }


def _compose_search_docs(df: pd.DataFrame) -> list[str]:
    titles = df["title"].fillna("").tolist()
    skills = [" ".join(_split_json_skills(js)) for js in df["skills_clean_json"].tolist()]
    jds = df["job_description"].fillna("").tolist()
    quals = df["min_qual_text"].fillna("").tolist()
    return [
        f"{t} {s} {jd} {q}".strip() for t, s, jd, q in zip(titles, skills, jds, quals, strict=False)
    ]


def _ndcg_at_k(relevances: list[int], k: int = 10) -> float:
    rel = np.asarray(relevances[:k], dtype=np.float64)
    if rel.sum() == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(rel) + 2))
    dcg = float(np.sum(rel / discounts))
    ideal = np.sort(rel)[::-1]
    idcg = float(np.sum(ideal / discounts))
    return dcg / idcg if idcg > 0 else 0.0


def _evaluate_retrieval_benchmark(
    clean_df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    svd: TruncatedSVD,
    normalizer: Normalizer,
    X_tfidf: sparse.csr_matrix,
    X_lsa: np.ndarray,
    *,
    n_queries: int = 400,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Evaluate BM25 rerank, TF-IDF cosine, LSA-64 cosine, and Hybrid on held-out role queries."""
    norm_titles = clean_df["normalized_title"].fillna("")
    title_counts = norm_titles.value_counts()
    valid_titles = set(title_counts[title_counts >= 5].index) - {"", "Full-time"}
    eligible_idx = np.where(norm_titles.isin(valid_titles) & (clean_df["skills_count"] >= 3))[0]
    if len(eligible_idx) < 20:
        return {}

    rng = np.random.default_rng(random_state)
    q_indices = rng.choice(eligible_idx, size=min(n_queries, len(eligible_idx)), replace=False)

    methods = ["tfidf_sparse", "lsa_dense", "hybrid_tfidf_lsa", "bm25_rerank"]
    accum: dict[str, dict[str, list[float]]] = {
        m: {"mrr10": [], "recall10": [], "ndcg10": []} for m in methods
    }

    doc_tokens_cache: dict[int, list[str]] = {}
    docs_raw = (
        clean_df["title"].fillna("")
        + " "
        + clean_df["skills_clean_json"].map(lambda js: " ".join(_split_json_skills(js)))
        + " "
        + clean_df["job_description"].fillna("")
    ).tolist()

    for idx in q_indices:
        target_title = norm_titles.iloc[idx]
        # Query intentionally masks title: uses skills + description only!
        q_skills = " ".join(_split_json_skills(clean_df.iloc[idx]["skills_clean_json"]))
        q_text = f"{q_skills} {clean_df.iloc[idx]['job_description']}".strip()

        q_tf = vectorizer.transform([q_text])
        q_lsa = normalizer.transform(svd.transform(q_tf)).astype(np.float32).ravel()

        scores_tf = (X_tfidf @ q_tf.T).toarray().ravel()
        scores_lsa = X_lsa @ q_lsa
        scores_hyb = 0.55 * scores_tf + 0.45 * scores_lsa

        # Exclude exact query row itself
        scores_tf[idx] = -1e9
        scores_lsa[idx] = -1e9
        scores_hyb[idx] = -1e9

        top_k_eval = min(10, len(scores_tf))
        top_tf = np.argsort(scores_tf)[::-1][:top_k_eval]
        top_lsa = np.argsort(scores_lsa)[::-1][:top_k_eval]
        top_hyb = np.argsort(scores_hyb)[::-1][:top_k_eval]

        # BM25Okapi over top-150 TF-IDF candidate pool
        pool_k = min(150, len(scores_tf))
        cand_pool = np.argsort(scores_tf)[::-1][:pool_k]
        tokenized_pool = []
        for c_i in cand_pool:
            if c_i not in doc_tokens_cache:
                doc_tokens_cache[c_i] = _TOKEN_RE.findall(docs_raw[c_i].lower())
            tokenized_pool.append(doc_tokens_cache[c_i])
        bm25 = BM25Okapi(tokenized_pool)
        bm25_scores = bm25.get_scores(_TOKEN_RE.findall(q_text.lower()))
        top_bm25 = cand_pool[np.argsort(bm25_scores)[::-1][:top_k_eval]]

        for m_name, top_ids in [
            ("tfidf_sparse", top_tf),
            ("lsa_dense", top_lsa),
            ("hybrid_tfidf_lsa", top_hyb),
            ("bm25_rerank", top_bm25),
        ]:
            rels = [1 if norm_titles.iloc[j] == target_title else 0 for j in top_ids]
            mrr = next((1.0 / (rank + 1) for rank, r in enumerate(rels) if r == 1), 0.0)
            rec = 1.0 if any(rels) else 0.0
            ndcg = _ndcg_at_k(rels, k=10)
            accum[m_name]["mrr10"].append(mrr)
            accum[m_name]["recall10"].append(rec)
            accum[m_name]["ndcg10"].append(ndcg)

    return {
        m: {
            "mrr_at_10": round(float(np.mean(vals["mrr10"])), 4),
            "recall_at_10": round(float(np.mean(vals["recall10"])), 4),
            "ndcg_at_10": round(float(np.mean(vals["ndcg10"])), 4),
            "evaluated_queries": int(len(q_indices)),
        }
        for m, vals in accum.items()
    }


def train_retrieval_and_skills(
    clean_df: pd.DataFrame, settings: AppSettings | None = None
) -> dict[str, Any]:
    """Build skill co-occurrence, clusters, and hybrid search artifacts."""
    cfg = settings or get_settings()
    ml_cfg = cfg.config["ml"]
    seed = int(ml_cfg["random_state"])
    svd_dims = int(ml_cfg["retrieval_svd_dims"])

    logger.info("Computing skill PMI co-occurrence & skill-profile clusters...")
    cooccurrence = compute_skill_cooccurrence(clean_df)
    clustering_report = cluster_skill_profiles(
        clean_df,
        min_df=int(ml_cfg["skill_cluster_min_df"]),
        k_candidates=list(ml_cfg["skill_cluster_k_candidates"]),
        random_state=seed,
    )

    # Persist skills intelligence summary alongside analytics_summary.json
    if cfg.analytics_summary_path.exists():
        analytics = json.loads(cfg.analytics_summary_path.read_text(encoding="utf-8"))
        analytics["skills_intelligence"] = {
            "cooccurrence": cooccurrence,
            "clustering": clustering_report,
        }
        cfg.analytics_summary_path.write_text(json.dumps(analytics, indent=2), encoding="utf-8")

    logger.info(
        "Building hybrid TF-IDF + LSA(%d) retrieval index over %d postings...",
        svd_dims,
        len(clean_df),
    )
    docs = _compose_search_docs(clean_df)
    vectorizer = TfidfVectorizer(
        max_features=12000,
        min_df=3,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_tfidf = vectorizer.fit_transform(docs)
    n_comp = min(svd_dims, max(2, X_tfidf.shape[1] - 1), max(2, X_tfidf.shape[0] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    normalizer = Normalizer(copy=False)
    X_lsa = normalizer.fit_transform(svd.fit_transform(X_tfidf)).astype(np.float32)

    ir_metrics = _evaluate_retrieval_benchmark(
        clean_df,
        vectorizer,
        svd,
        normalizer,
        X_tfidf,
        X_lsa,
        n_queries=400,
        random_state=seed,
    )
    logger.info("Retrieval benchmark: %s", ir_metrics)

    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    vec_path = cfg.models_dir / "retrieval_vectorizer.joblib"
    lsa_path = cfg.models_dir / "retrieval_index.npz"
    tfidf_path = cfg.models_dir / "retrieval_tfidf.npz"

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "svd": svd,
            "normalizer": normalizer,
            "default_alpha": 1.0,
        },
        vec_path,
        compress=3,
    )
    np.savez_compressed(
        lsa_path,
        X_lsa=X_lsa,
        job_ids=clean_df["job_id"].to_numpy(dtype=np.int64),
    )
    sparse.save_npz(tfidf_path, X_tfidf.tocsr())

    return {
        "skill_cooccurrence_vocab": len(cooccurrence),
        "clustering": {
            "selected_algorithm": clustering_report.get("selected_algorithm", "kmeans"),
            "selected_k": clustering_report.get("selected_k"),
            "silhouette_scores": clustering_report.get("silhouette_scores"),
            "tagged_postings_clustered": clustering_report.get("tagged_postings_clustered"),
        },
        "retrieval": {
            "corpus_size": int(len(clean_df)),
            "tfidf_vocab_size": int(len(vectorizer.vocabulary_)),
            "lsa_dims": int(n_comp),
            "selected_winner": "tfidf_uniform",
            "default_alpha": 1.0,
            "benchmark_title_masked": ir_metrics,
        },
        "artifacts": [vec_path.name, lsa_path.name, tfidf_path.name],
    }


class HybridSearchEngine:
    """In-memory TF-IDF + optional LSA similarity search and skill-gap analyzer."""

    def __init__(self, models_dir: Path, db_path: Path) -> None:
        vec_bundle = joblib.load(models_dir / "retrieval_vectorizer.joblib")
        self.vectorizer: TfidfVectorizer = vec_bundle["vectorizer"]
        self.svd: TruncatedSVD = vec_bundle["svd"]
        self.normalizer: Normalizer = vec_bundle["normalizer"]
        self.default_alpha: float = float(vec_bundle.get("default_alpha", 0.55))

        idx_npz = np.load(models_dir / "retrieval_index.npz")
        self.X_lsa: np.ndarray = idx_npz["X_lsa"]
        self.job_ids: np.ndarray = idx_npz["job_ids"]
        self.id_to_row = {int(jid): i for i, jid in enumerate(self.job_ids)}
        self.X_tfidf: sparse.csr_matrix = sparse.load_npz(models_dir / "retrieval_tfidf.npz")
        self.db_path = db_path

    def _filtered_row_indices(
        self,
        *,
        country: str | None = None,
        work_model: str | None = None,
        job_level: str | None = None,
    ) -> np.ndarray | None:
        clauses: list[str] = []
        params: list[Any] = []
        if country:
            clauses.append("country_clean = ?")
            params.append(country)
        if work_model:
            clauses.append("work_model_clean = ?")
            params.append(work_model)
        if job_level:
            clauses.append("job_level_clean = ?")
            params.append(job_level)
        if not clauses:
            return None

        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(
                f"SELECT job_id FROM jobs WHERE {' AND '.join(clauses)}", params
            ).fetchall()
        finally:
            conn.close()
        idx_list = [self.id_to_row[int(r[0])] for r in rows if int(r[0]) in self.id_to_row]
        return np.array(idx_list, dtype=np.int64)

    def search_similar(
        self,
        *,
        query_text: str,
        user_skills: list[str] | None = None,
        country: str | None = None,
        work_model: str | None = None,
        job_level: str | None = None,
        top_k: int = 10,
        alpha: float | None = None,
    ) -> dict[str, Any]:
        """Retrieve top similar postings and compute missing skill gaps."""
        eff_alpha = self.default_alpha if alpha is None else float(alpha)
        canon_user_skills = canonicalize_skills_list(user_skills or [])
        full_query = f"{query_text} {' '.join(canon_user_skills)}".strip()
        if not full_query:
            return {
                "results": [],
                "skill_gap": [],
                "matched_salary_summary": None,
                "user_skills_canonical": canon_user_skills,
            }

        q_tf = self.vectorizer.transform([full_query])
        q_lsa = (
            self.normalizer.transform(self.svd.transform(q_tf)).astype(np.float32).ravel()
            if eff_alpha < 1.0
            else None
        )

        cand_rows = self._filtered_row_indices(
            country=country, work_model=work_model, job_level=job_level
        )
        if cand_rows is not None and len(cand_rows) == 0:
            return {
                "results": [],
                "skill_gap": [],
                "matched_salary_summary": None,
                "user_skills_canonical": canon_user_skills,
            }

        tf_sub = self.X_tfidf if cand_rows is None else self.X_tfidf[cand_rows]
        scores_tf = (tf_sub @ q_tf.T).toarray().ravel()
        if q_lsa is None:
            scores = scores_tf
        else:
            lsa_sub = self.X_lsa if cand_rows is None else self.X_lsa[cand_rows]
            scores_lsa = lsa_sub @ q_lsa
            scores = (
                scores_lsa
                if eff_alpha <= 0.0
                else eff_alpha * scores_tf + (1.0 - eff_alpha) * scores_lsa
            )

        k_eff = min(top_k, len(scores))
        top_local = np.argpartition(scores, -k_eff)[-k_eff:]
        top_local = top_local[np.argsort(scores[top_local])[::-1]]
        top_row_indices = top_local if cand_rows is None else cand_rows[top_local]
        top_scores = scores[top_local]

        selected_job_ids = [int(self.job_ids[i]) for i in top_row_indices]
        placeholders = ", ".join(["?"] * len(selected_job_ids))
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                f"""
                SELECT job_id, title, company_name, ats_clean, work_model_clean,
                       job_level_clean, country_clean, location_resolved,
                       skills_clean_json, annual_usd_clean, pay_basis_clean,
                       job_description
                FROM jobs
                WHERE job_id IN ({placeholders})
                """,
                selected_job_ids,
            ).fetchall()
        finally:
            conn.close()

        row_map = {int(r["job_id"]): dict(r) for r in rows}
        results: list[dict[str, Any]] = []
        matched_skill_counts: collections.Counter[str] = collections.Counter()
        matched_salaries: list[float] = []

        user_skill_lower = {s.lower() for s in canon_user_skills}
        for jid, score in zip(selected_job_ids, top_scores, strict=False):
            rec = row_map.get(jid)
            if not rec:
                continue
            sk_list = json.loads(rec.pop("skills_clean_json") or "[]")
            rec["skills"] = sk_list
            rec["similarity_score"] = round(float(score), 4)
            results.append(rec)
            for sk in sk_list:
                matched_skill_counts[sk] += 1
            if rec.get("annual_usd_clean"):
                matched_salaries.append(float(rec["annual_usd_clean"]))

        missing_skills = [
            {
                "skill": sk,
                "frequency_in_matches": int(cnt),
                "match_share_pct": round(cnt / max(len(results), 1) * 100, 1),
            }
            for sk, cnt in matched_skill_counts.most_common(30)
            if sk.lower() not in user_skill_lower
        ][:12]

        sal_summary = None
        if matched_salaries:
            arr = np.array(matched_salaries, dtype=np.float64)
            sal_summary = {
                "sample_count": len(matched_salaries),
                "median_annual_usd": round(float(np.median(arr)), 0),
                "min_annual_usd": round(float(np.min(arr)), 0),
                "max_annual_usd": round(float(np.max(arr)), 0),
            }

        return {
            "results": results,
            "skill_gap": missing_skills,
            "matched_salary_summary": sal_summary,
            "user_skills_canonical": canon_user_skills,
        }

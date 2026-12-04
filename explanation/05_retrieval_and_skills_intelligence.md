# 05 — Job Retrieval, Skill-Gap Analysis & Skills Intelligence

Beyond structured SQL filtering and supervised predictions, [`skills_and_search.py`](../src/job_intel/ml/skills_and_search.py) powers two core discovery engines:
1. **Job Similarity Search & Skill-Gap Analyzer** (`/search`, `/api/v1/search/similar`)
2. **PMI Co-Occurrence Graph & KMeans (`k=19`) Skill Taxonomy** (`/skills`, `/api/v1/analytics/skills`)

---

## 1. Part A: Job Similarity Search & 11-Configuration IR Benchmark

### How the Hybrid Search Index Works (`HybridSearchEngine`)
At build time, `train_retrieval_and_skills()` vectorizes every posting (`112,816` rows) into two complementary representations persisted under `models/`:
- **Lexical Sparse Index (`retrieval_tfidf.npz`, `63.47 MB`):** A 12,000-term TF-IDF Compressed Sparse Row (CSR) matrix produced by `retrieval_vectorizer.joblib`. Exact technical keywords (`"PyTorch"`, `"Kubernetes"`, `"CPR"`) score high cosine similarity cleanly.
- **Dense Semantic LSA Index (`retrieval_index.npz`, `27.54 MB` `float32` + `job_ids`):** A `64`-dimensional L2-normalized `TruncatedSVD` projection (`X_lsa`) compressing synonym structures into compact dense vectors.

```mermaid
flowchart LR
  accTitle: Filtered Hybrid Retrieval and Skill-Gap Pipeline
  accDescr: User query and skills filter candidate rows in SQLite first, compute TF-IDF and optional LSA similarity, rank top-K postings, and extract missing high-frequency skills.
  Q["Query Text + User Skills + Filters"] --> SQL["SQLite Filter Query (country, work_model, job_level)"]
  SQL -->|"matching job_ids"| SLICE["Slice X_tfidf CSR and X_lsa"]
  Q --> VEC["retrieval_vectorizer.transform(query_text)"]
  VEC --> SCORE["alpha * cosine(tfidf) + (1 - alpha) * cosine(lsa)"]
  SLICE --> SCORE
  SCORE --> TOPK["Top-K Ranked Postings"]
  TOPK --> GAP["Compare Top-K Skills vs user_skills -> skill_gap + matched_salary_summary"]
```

### Why Uniform Sparse TF-IDF (`default_alpha = 1.0`) Beat Hybrid Blending & BM25
To prevent subjective "looks relevant" cherry-picking, [`benchmark.py`](../src/job_intel/ml/benchmark.py) evaluated **11 rankers** on an honest **title-masked benchmark** (`400` dev queries across 5 CV folds + `400` held-out test queries). Each query **hid the posting's `title`** and searched using `skills + job_description` alone, checking whether another posting with the exact same `normalized_title` landed in the top 10.

| Ranker Configuration | Dev CV `MRR@10` (`± Std`) | Dev CV `Recall@10` | Dev CV `nDCG@10` | Latency (`ms/q`) |
|---|---:|---:|---:|---:|
| **`tfidf_uniform` (`1:1:1`, promoted `alpha=1.0`)** | **`0.6897 ± 0.0981`** | `0.8500` | **`0.7119`** | `58.91 ms` |
| `tfidf_weighted_221` (`2:2:1`) | `0.6834 ± 0.1002` | **`0.8550`** | `0.7077` | `58.61 ms` |
| `hybrid_w221_lsa_a55` (previous baseline, `α=0.55`) | `0.6806 ± 0.0897` | `0.8475` | `0.7023` | `63.74 ms` |
| `hybrid_w221_lsa_a80` (`α=0.80`) | `0.6806 ± 0.1046` | `0.8450` | `0.7034` | `63.74 ms` |
| `hybrid_w131_lsa_a85` (`α=0.85`) | `0.6595 ± 0.0912` | `0.8350` | `0.6851` | `68.56 ms` |
| `tfidf_weighted_131` (`1:3:1`) | `0.6544 ± 0.0967` | `0.8350` | `0.6850` | `63.16 ms` |
| `bm25_default_k15_b75` (`k1=1.5, b=0.75`) | `0.6351 ± 0.0907` | `0.8050` | `0.6581` | `81.27 ms` |
| `bm25_tuned_w_k12_b40` (`k1=1.2, b=0.40`) | `0.6343 ± 0.0793` | `0.8000` | `0.6567` | `88.51 ms` |
| `bm25_tuned_w_k09_b25` (`k1=0.9, b=0.25`) | `0.6273 ± 0.0767` | `0.7925` | `0.6518` | `80.11 ms` |
| `tfidf_field_split_55_45` | `0.5979 ± 0.0642` | `0.7750` | `0.6263` | `71.96 ms` |
| `lsa_64_dense` (pure `α=0.0`) | `0.5184 ± 0.0570` | `0.7425` | `0.5628` | **`5.13 ms`** |

- **Held-Out Test (`400` unseen queries):** `tfidf_uniform` achieved **`MRR@10 = 0.7336`**, **`Recall@10 = 0.8900`**, **`nDCG@10 = 0.7565`** at **`40.54 ms/query`**, replacing the earlier `hybrid_w221_lsa_a55` default (`Recall@10 = 0.8775`, `nDCG@10 = 0.7525`, `44.00 ms/query`).
- **Why Sparse Won & Why LSA Remains Available:** Specific niche skills and role nouns carry decisive identity; squeezing 12,000 dimensions down to 64 blurred fine distinctions (`lsa_64_dense` scored `0.5184` CV MRR@10). Still, keeping the compact `27.54 MB` LSA matrix lets users drag the `alpha` slider on `/search` whenever they want conceptual similarity over exact keyword matching.

### Important Search Code Example (`HybridSearchEngine.search_similar`)

```python
res = engine.search_similar(
    query_text="machine learning python data modeling",
    user_skills=["Python"],
    top_k=5,
)
# res["results"] -> top-K matched postings with similarity score & pay metadata
# res["skill_gap"] -> frequent skills in matched roles NOT in canonicalized user_skills
```
- **What it does:** Canonicalizes `user_skills` (using the exact same `canonicalize_skills_list` logic from `cleaning.py`), filters allowed corpus rows via SQLite (`_filtered_row_indices`), blends cosine scores using `alpha` (defaulting to `default_alpha = 1.0`), fetches full metadata from SQLite for just the winning `top_k` IDs, and returns prioritized missing skills (`"SQL"`, etc.) alongside `matched_salary_summary`.

---

## 2. Part B: Skills Intelligence — PMI Co-Occurrence & KMeans (`k=19`)

Because the dataset's `industry` field is `93.5%` empty, we organize the labor market bottom-up from the skills employers actually request across `80,250` tagged rows (`53,460` unique canonical skills).

### 1. Pointwise Mutual Information (`compute_skill_cooccurrence`)
Simply counting skill co-appearances pairs everything with generic soft skills like `"Communication"` or `"Customer Service"`. Instead, we compute **Lift** and **PMI** across the **top `350` skills** (`min_pair_count = 25`, keeping top `10` partners per skill):

$$\text{Lift}(A, B) = \frac{P(A, B)}{P(A) \cdot P(B)}, \qquad \text{PMI}(A, B) = \log_2 \text{Lift}(A, B)$$

- **What it measures:** How many times more likely skills $A$ and $B$ are to appear together than if assigned independently. High PMI surfaces true domain ecosystems (`Python` <-> `PyTorch`, `SQL`, `AWS`, `Spark`) while ignoring noisy baseline popularity.

### 2. Unsupervised Skill Clustering (`cluster_skill_profiles` + `k=12..24` Sweep)

#### Pipeline Architecture
For `80,220` postings with `skills_count >= 2` (`64,176` dev / `16,044` held-out test):
1. `CountVectorizer(min_df=30, binary=True)` converts each posting's canonical skills into binary presence/absence indicators.
2. `TruncatedSVD(n_components=30)` reduces sparse binary skill vectors into 30 latent skill axes.
3. `Normalizer(norm="l2")` scales every posting to unit length so Euclidean distances in `KMeans` act directly on **cosine similarity** (directional skill mix, regardless of whether a posting lists 4 skills or 20 skills).
4. `KMeans(n_clusters=19)` assigns each posting to an occupational family.

#### Why Exact `KMeans` & Why `k=19`?
- **Algorithm Selection (`benchmark_clustering_models`):** On initial CV grids (`k=8..16`), exact `KMeans` consistently achieved higher Silhouette (`0.3002` at `k=16`) than approximate `MiniBatchKMeans` (`0.2861`). Hierarchical `AgglomerativeClustering(ward)` was tested on `5,000`-row subsamples because a dense pairwise matrix on all `80k` postings requires ~`25.8 GB` RAM; even on 5k subsamples, Ward linkage lagged far behind (`0.1926` Silhouette at `k=16`).
- **Focused Dev-Only `k=12..24` Selection:** A leak-free dev CV sweep tested `k=12..24` while keeping the `16,044`-row test set untouched:
  - `k=12..16`: Silhouette climbed from `0.2790` (`k=12`) to `0.3010` (`k=15`), `0.2994` (`k=16`).
  - `k=17` (compact runner-up): Silhouette `0.3122 ± 0.0064`, `CH = 304.0`.
  - **`kmeans_k19`** (**Promoted Winner**): **`Cosine Silhouette = 0.3190 ± 0.0055`**, **`Calinski-Harabasz = 300.1 ± 4.1`**, dev inertia **`27,122.6`** (sharpest elbow gain), `0` clusters below 2% (`3.29%` to `11.13%`), `19/19` unique top-3 skill signatures, and **`71.2%`** mean top-1 dominant-skill purity.
  - `k >= 20`: Higher `k` (`21..24`) plateaued CH (`296.1` down to `290.6`) and over-fragmented generic `"Customer Service / Communication"` bundles rather than discovering new technical domains.
- **Untouched Held-Out Test Confirmation (`8,000` sample):** Promoting `k=19` lifted held-out test **`Cosine Silhouette` to `0.3349`** and **`Calinski-Harabasz` to `501.7`** (up from `0.3128 / 495.0` at `k=16`).
- **Full-Corpus Promoted Taxonomy:** Across all `80,220` tagged postings, the `19` clusters span `2,518` (`3.14%`) to `7,546` (`9.41%`) postings with distinct median annual compensation (`$41,600` in retail/cash handling up to `$138,100` in software/data/stakeholder tracks).

---

**Next:** [06 — API, Frontend & Testing](./06_api_frontend_and_testing.md)


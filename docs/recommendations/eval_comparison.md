# Embedder comparison (AI-C5)

Same 20 test users, K = 5, seed = 42. Main = one hidden place per user; all-LOO = every saved place hidden in turn.

| Method | Hit rate@5 (main) | Precision@5 (main) | Hit rate@5 (all-LOO) | Precision@5 (all-LOO) |
|---|---|---|---|---|
| TF-IDF | 0.45 (9/20) | 0.090 | 0.55 (66/120) | 0.110 |
| multilingual-e5-small | 0.35 (7/20) | 0.070 | 0.51 (61/120) | 0.102 |
| Multilingual SBERT (paraphrase-multilingual-MiniLM-L12-v2) | 0.30 (6/20) | 0.060 | 0.42 (51/120) | 0.085 |
| Sentence-BERT (all-MiniLM-L6-v2) | 0.25 (5/20) | 0.050 | 0.40 (48/120) | 0.080 |
| Most popular (baseline) | 0.00 (0/20) | 0.000 | 0.03 (3/120) | 0.005 |

Per-user details: `eval_results_<embedder>.md`.

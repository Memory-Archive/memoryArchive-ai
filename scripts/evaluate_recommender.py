"""Offline evaluation of the place recommender (AI-C5).

Leave-one-out: each test user has a list of saved places. One saved place is
hidden, the rest are given to the recommender, and we check whether the hidden
place appears in the top 5. The same check is done for a "most popular"
baseline (top places by popularity, excluding what the user already saved).

Metrics (per method, averaged over users):
  Hit rate@5    = share of users whose hidden place is in the top 5
  Precision@5   = (relevant items in top 5) / 5. With one hidden place per
                  user this is hit/5, so its maximum is 0.20.

Two runs:
  main    - one hidden place per user, picked at random with a fixed seed
  all-LOO - every saved place hidden in turn (120 trials, more stable)

Run from the repo root:
  python scripts/evaluate_recommender.py                  # tfidf, sbert, msbert and e5 + comparison table
  python scripts/evaluate_recommender.py --embedder msbert  # one embedder only
Writes docs/recommendations/eval_results_<embedder>.md and eval_comparison.md.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.recommender import DATA_PATH, EMBEDDERS, Recommender  # noqa: E402

OUT = ROOT / "docs" / "recommendations"
K = 5
SEED = 42
LABEL = {"tfidf": "TF-IDF", "sbert": "Sentence-BERT (all-MiniLM-L6-v2)", "msbert": "Multilingual SBERT (paraphrase-multilingual-MiniLM-L12-v2)", "e5": "multilingual-e5-small"}

# 20 hand-built test users. Each mixes a main taste with 1 off-theme place,
# like real users. status: V = visited, W = want to visit. ratings are optional.
TEST_USERS = [
    ("Zamalek coffee lover", [("Cake Cafe - Zamalek", "V", 5), ("Pottery Cafe", "V", 4), ("FIKA - Zamalek", "V", None), ("Sufi Bookstore", "W", None), ("Granita", "V", 4), ("Cairo Tower", "V", 3)]),
    ("Downtown old-cafe fan", [("Cafe Riche", "V", 5), ("Groppi", "V", 4), ("Zahret El Bustan", "V", None), ("El Horreya Cafe", "V", 4), ("Borsa Cafe", "W", None), ("Egyptian Museum in Tahrir", "V", 3)]),
    ("Alex seafood fan", [("Kadoura", "V", 5), ("Fish Market", "V", 4), ("White & Blue Greek Nautical Club", "V", 5), ("Samakmak", "W", None), ("Abou Ashraf", "V", None), ("Citadel of Qaitbay", "V", 4)]),
    ("Egyptian street-food lover", [("Abou Tarek Koshary", "V", 5), ("Koshary El Tahrir - Downtown", "V", 4), ("Felfela - Downtown", "V", 4), ("Kebdet El Prince", "W", None), ("El Shabrawy - Mohandessin", "V", None), ("Mohamed Ahmed", "V", 5)]),
    ("Dessert tooth", [("El Abd Patisserie", "V", 5), ("Mandarine Koueider - Zamalek", "V", 4), ("Azza Ice Cream", "V", 5), ("El Sheikh Wafik", "W", None), ("NOLA Cupcakes", "V", None), ("Al-Azhar Park", "V", 4)]),
    ("Cairo park walker", [("Al-Azhar Park", "V", 5), ("Orman Botanical Garden", "V", 4), ("International Park", "V", None), ("Family Park", "W", None), ("Fish Garden", "V", 3), ("Simonds Zamalek", "V", None)]),
    ("Alexandria gardens", [("Montaza Palace Gardens", "V", 5), ("Shallalat Gardens", "V", 4), ("Antoniadis Garden", "W", None), ("Nouzha Garden", "V", None), ("Alexandria Corniche", "V", 5), ("Trianon", "V", 4)]),
    ("Islamic Cairo explorer", [("Al-Muizz Street", "V", 5), ("Khan el-Khalili", "V", 4), ("Bayt Al-Suhaymi", "V", None), ("Qalawun Complex", "W", None), ("Al-Azhar Mosque", "V", 4), ("El Fishawy Cafe", "V", 5)]),
    ("Pharaonic history buff", [("Great Pyramid of Giza", "V", 5), ("Grand Egyptian Museum", "V", 5), ("Step Pyramid of Djoser", "V", None), ("Karnak Temple", "W", None), ("Valley of the Kings", "W", None), ("9 Pyramids Lounge", "V", 3)]),
    ("Red Sea beach person", [("Naama Bay", "V", 5), ("Dahab Lagoon", "V", 5), ("Giftun Island", "V", None), ("Mahmya Beach", "W", None), ("Abu Dabbab Bay", "W", None), ("Ralph's German Bakery", "V", 4)]),
    ("North coast summer", [("Marina El Alamein Beach", "V", 4), ("Sidi Abdel Rahman Beach", "V", 5), ("Agiba Beach", "W", None), ("Agami Beach", "V", None), ("Bianki Beach", "V", 3), ("Mall of Egypt", "V", None)]),
    ("New Cairo mall-goer", [("Cairo Festival City Mall", "V", 5), ("Downtown Mall - New Cairo", "V", 4), ("The Waterway", "V", None), ("Point 90 Mall", "V", None), ("Concord Plaza", "W", None), ("Kazoku - Swan Lake", "V", 5)]),
    ("Sheikh Zayed foodie", [("Em Sherif - Park St", "V", 5), ("Sachi - Park St", "V", 4), ("Mayrig - Arkan", "V", None), ("Willow's - Arkan", "W", None), ("Izakaya - Palm Central", "V", 4), ("Arkan Plaza", "V", None)]),
    ("Heliopolis local", [("Le Chantilly", "V", 4), ("Groppi - Korba", "V", None), ("Nomadic Coffee - Korba", "V", 4), ("Ayadina - Korba", "W", None), ("Baron Empain Palace", "V", 5), ("Merryland Park", "V", None)]),
    ("Maadi regular", [("Lucille's", "V", 5), ("Caffe Greco - Maadi", "V", 4), ("Tabla Luna", "V", None), ("Kazouza", "W", None), ("The Platform", "V", 4), ("Wadi Degla Protectorate", "V", None)]),
    ("Culture night-outer", [("El Sawy Culturewheel", "V", 5), ("Cairo Jazz Club", "V", 4), ("Cairo Opera House", "V", None), ("Cinema Zawya", "W", None), ("Darb 1718", "V", None), ("Kafein", "V", 3)]),
    ("Alex old-cafe fan", [("Brazilian Coffee Stores", "V", 5), ("Delices Patisserie", "V", 4), ("Athineos", "V", None), ("Sofianopoulo Coffee Store", "W", None), ("Selsela Cafe", "V", 4), ("Bibliotheca Alexandrina", "V", 5)]),
    ("Family with kids", [("KidZania Cairo", "V", 5), ("Ski Egypt", "V", 5), ("Dream Park", "V", None), ("Magic Galaxy - City Stars", "W", None), ("Giza Zoo", "V", 3), ("Buffalo Burger - Mohandessin", "V", 4)]),
    ("Desert & oasis traveller", [("Siwa Salt Lakes", "V", 5), ("White Desert National Park", "V", 5), ("Cleopatra's Spring", "V", None), ("Wadi El Rayan Waterfalls", "W", None), ("Great Sand Sea Dunes", "W", None), ("Tunis Village", "V", 4)]),
    ("Lebanese & mezze lover", [("Taboula - Garden City", "V", 4), ("Leila - Cairo Festival City", "V", 5), ("Tamara Lebanese Bistro", "V", None), ("Babel - Waterway", "W", None), ("Leila - Kafr Abdo", "V", 4), ("Cilantro - Zamalek", "V", None)]),
]


def _build(places):
    by_name = {p["name"]: int(p["id"]) for p in places}
    users = []
    for uname, items in TEST_USERS:
        saved = []
        for name, st, rating in items:
            if name not in by_name:
                raise KeyError(f"{uname}: unknown place {name!r}")
            saved.append((by_name[name], "visited" if st == "V" else "want_to_visit", rating))
        users.append((uname, saved))
    return users


def _popular_top(rec: Recommender, exclude: set[int], k: int) -> list[int]:
    return [r["placeId"] for r in rec.popular(exclude, k)]


def _model_top(rec: Recommender, visible, k: int) -> list[int]:
    saved = [{"placeId": pid, "status": st} for pid, st, _ in visible]
    ratings = {pid: r for pid, _, r in visible if r is not None}
    return [r["placeId"] for r in rec.recommend(saved, ratings, k)]


def run(rec: Recommender, users, mode: str = "main"):
    rng = random.Random(SEED)
    rows, stats = [], {"model": [], "popular": []}
    for uname, saved in users:
        hide_idx = [rng.randrange(len(saved))] if mode == "main" else range(len(saved))
        for h in hide_idx:
            hidden = saved[h][0]
            visible = saved[:h] + saved[h + 1:]
            m = _model_top(rec, visible, K)
            p = _popular_top(rec, {pid for pid, _, _ in visible}, K)
            stats["model"].append(hidden in m)
            stats["popular"].append(hidden in p)
            if mode == "main":
                rows.append((uname, hidden, hidden in m, hidden in p))
    summary = {}
    for k, hits in stats.items():
        hr = sum(hits) / len(hits)
        summary[k] = {"hit_rate": hr, "precision": hr / K, "n": len(hits), "hits": sum(hits)}
    return summary, rows


def table(s):
    return (
        "| Method | Hit rate@5 | Precision@5 |\n|---|---|---|\n"
        f"| Our model (embeddings) | {s['model']['hit_rate']:.2f} ({s['model']['hits']}/{s['model']['n']}) | {s['model']['precision']:.3f} |\n"
        f"| Most popular (baseline) | {s['popular']['hit_rate']:.2f} ({s['popular']['hits']}/{s['popular']['n']}) | {s['popular']['precision']:.3f} |\n"
    )


def evaluate(places, embedder: str):
    names = {int(p["id"]): p["name"] for p in places}
    rec = Recommender(places, embedder)
    if rec.backend != embedder:
        sys.exit(f"{embedder}: model could not load (fell back to {rec.backend}); not writing results")
    users = _build(places)
    main_sum, rows = run(rec, users, "main")
    loo_sum, _ = run(rec, users, "all")
    per_user = "| Test user | Hidden place | Model top 5 | Popular top 5 |\n|---|---|---|---|\n" + "".join(
        f"| {u} | {names[h]} | {'✓' if m else '✗'} | {'✓' if p else '✗'} |\n" for u, h, m, p in rows
    )
    md = f"""# Recommender evaluation (AI-C5)

Embedding backend: **{rec.backend}** · {len(places)} places · {len(users)} test users · K = {K} · seed = {SEED}

## Main result (one hidden place per user)

{table(main_sum)}
Precision@5 is hit/5 because each user has exactly one hidden place, so its maximum is 0.20.

## Check: every saved place hidden in turn ({loo_sum['model']['n']} trials)

{table(loo_sum)}
## Per-user results (main run)

{per_user}"""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"eval_results_{embedder}.md").write_text(md, encoding="utf-8")
    print(f"{embedder:6} main {main_sum['model']['hit_rate']:.2f}  all-LOO {loo_sum['model']['hit_rate']:.2f}")
    return main_sum, loo_sum


def comparison(results: dict):
    def cell(s):
        return f"{s['hit_rate']:.2f} ({s['hits']}/{s['n']})"
    rows = [(LABEL[e], m["model"], l["model"]) for e, (m, l) in results.items()]
    m0, l0 = next(iter(results.values()))
    rows.append(("Most popular (baseline)", m0["popular"], l0["popular"]))
    rows.sort(key=lambda r: -r[2]["hit_rate"])
    body = "".join(f"| {name} | {cell(m)} | {m['precision']:.3f} | {cell(l)} | {l['precision']:.3f} |\n" for name, m, l in rows)
    md = f"""# Embedder comparison (AI-C5)

Same 20 test users, K = {K}, seed = {SEED}. Main = one hidden place per user; all-LOO = every saved place hidden in turn.

| Method | Hit rate@5 (main) | Precision@5 (main) | Hit rate@5 (all-LOO) | Precision@5 (all-LOO) |
|---|---|---|---|---|
{body}
Per-user details: `eval_results_<embedder>.md`.
"""
    (OUT / "eval_comparison.md").write_text(md, encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", choices=EMBEDDERS, help="run one embedder (default: all)")
    args = ap.parse_args()
    places = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    if args.embedder:
        evaluate(places, args.embedder)
        return
    comparison({e: evaluate(places, e) for e in EMBEDDERS})


if __name__ == "__main__":
    main()

# Recommender evaluation (AI-C5)

Embedding backend: **msbert** · 362 places · 20 test users · K = 5 · seed = 42

## Main result (one hidden place per user)

| Method | Hit rate@5 | Precision@5 |
|---|---|---|
| Our model (embeddings) | 0.30 (6/20) | 0.060 |
| Most popular (baseline) | 0.00 (0/20) | 0.000 |

Precision@5 is hit/5 because each user has exactly one hidden place, so its maximum is 0.20.

## Check: every saved place hidden in turn (120 trials)

| Method | Hit rate@5 | Precision@5 |
|---|---|---|
| Our model (embeddings) | 0.42 (51/120) | 0.085 |
| Most popular (baseline) | 0.03 (3/120) | 0.005 |

## Per-user results (main run)

| Test user | Hidden place | Model top 5 | Popular top 5 |
|---|---|---|---|
| Zamalek coffee lover | Cairo Tower | ✗ | ✗ |
| Downtown old-cafe fan | Cafe Riche | ✗ | ✗ |
| Alex seafood fan | Kadoura | ✓ | ✗ |
| Egyptian street-food lover | Mohamed Ahmed | ✗ | ✗ |
| Dessert tooth | Azza Ice Cream | ✗ | ✗ |
| Cairo park walker | Orman Botanical Garden | ✗ | ✗ |
| Alexandria gardens | Shallalat Gardens | ✓ | ✗ |
| Islamic Cairo explorer | Khan el-Khalili | ✗ | ✗ |
| Pharaonic history buff | 9 Pyramids Lounge | ✗ | ✗ |
| Red Sea beach person | Naama Bay | ✓ | ✗ |
| North coast summer | Mall of Egypt | ✗ | ✗ |
| New Cairo mall-goer | Kazoku - Swan Lake | ✗ | ✗ |
| Sheikh Zayed foodie | Izakaya - Palm Central | ✓ | ✗ |
| Heliopolis local | Le Chantilly | ✗ | ✗ |
| Maadi regular | The Platform | ✗ | ✗ |
| Culture night-outer | Cinema Zawya | ✓ | ✗ |
| Alex old-cafe fan | Brazilian Coffee Stores | ✗ | ✗ |
| Family with kids | KidZania Cairo | ✗ | ✗ |
| Desert & oasis traveller | Siwa Salt Lakes | ✗ | ✗ |
| Lebanese & mezze lover | Leila - Cairo Festival City | ✓ | ✗ |

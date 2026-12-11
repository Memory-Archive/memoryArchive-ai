import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.embedder import embed_passage, embed_query, dim

def similarity(a, b):
    return sum(x * y for x, y in zip(a, b))

memories = [
    "Beach day in Alexandria. Swimming with Sara and eating fish.",
    "Graduation party at the university with my family.",
    "Hiking in Sinai, we watched the sunrise from the mountain.",
    "يوم على البحر في الإسكندرية مع سارة",
]
query = "summer at the sea with Sara"

print("vector size:", dim())
q = embed_query(query)
for m in memories:
    print(f"{similarity(q, embed_passage(m)):.3f}  {m}")
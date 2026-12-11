from app.schemas import MemoryIn


def build_document(m: MemoryIn) -> str:
    parts = [
        m.title,
        m.description or "",
        f"Place: {m.place_name}" if m.place_name else "",
        f"Date: {m.memory_date:%d %B %Y}",
        "Tags: " + ", ".join(m.tags) if m.tags else "",
    ]
    return "\n".join(p for p in parts if p)
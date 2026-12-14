from contextlib import asynccontextmanager

from fastapi import FastAPI, APIRouter, Depends, BackgroundTasks, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.security import verify_internal_key
from app.schemas import MemoryIn, SearchIn, SearchOut, RecommendIn, Recommendation
from app.services import embedder, recommender, vector_store
from app.services.document import build_document


@asynccontextmanager
async def lifespan(app: FastAPI):
    vector_store.ensure_collection(embedder.dim())
    recommender.get_recommender()          # embed the places catalog once (~1 s with TF-IDF)
    yield


app = FastAPI(title="Memories Archive AI Service", lifespan=lifespan)
router = APIRouter(prefix="/ai", dependencies=[Depends(verify_internal_key)])


# ---------- semantic memory search ----------

def _index(m: MemoryIn) -> None:
    vector_store.upsert(m, embedder.embed_passage(build_document(m)))


@router.post("/memories/index", status_code=202)
def index_memory(m: MemoryIn, bg: BackgroundTasks):
    bg.add_task(_index, m)
    return {"status": "queued", "memory_id": m.memory_id}


@router.delete("/memories/{memory_id}", status_code=204)
def delete_memory(memory_id: str):
    vector_store.delete(memory_id)


@router.post("/memories/search", response_model=SearchOut)
def search(req: SearchIn):
    return SearchOut(results=vector_store.search(embedder.embed_query(req.query), req))


# ---------- place recommendations ----------

@router.post("/places/recommend", response_model=list[Recommendation], response_model_exclude_none=True)
def recommend_places(req: RecommendIn):
    return recommender.get_recommender().recommend(
        [s.model_dump(exclude_none=True) for s in req.savedPlaces],
        [r.model_dump() for r in req.ratings],
        req.limit,
        lat=req.lat,
        lng=req.lng,
        radius_km=req.radiusKm,
    )


app.include_router(router)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Recommendations answer 422 in the format of docs/recommendations/CONTRACT.md;
    # other routes keep FastAPI's default 422 body.
    if not request.url.path.startswith("/ai/places/"):
        return await request_validation_exception_handler(request, exc)
    details = []
    for e in exc.errors():
        loc = [str(x) for x in e.get("loc", []) if x != "body"]
        msg = e.get("msg", "invalid value").removeprefix("Value error, ")
        details.append({"field": ".".join(loc) or "body", "message": msg})
    return JSONResponse(status_code=422, content={
        "error": "Invalid request",
        "message": "; ".join(f"{d['field']}: {d['message']}" for d in details),
        "details": details,
    })


@app.get("/health")
def health():
    rec = recommender.loaded()
    return {
        "status": "ok",
        "recommender": {"embedder": rec.backend, "places": len(rec.places)} if rec else None,
    }

from contextlib import asynccontextmanager

from fastapi import FastAPI, APIRouter, Depends, BackgroundTasks

from app.core.security import verify_internal_key
from app.schemas import MemoryIn, SearchIn, SearchOut
from app.services import embedder, vector_store
from app.services.document import build_document


@asynccontextmanager
async def lifespan(app: FastAPI):
    vector_store.ensure_collection(embedder.dim())  # also loads the model at startup
    yield


app = FastAPI(title="Memories Archive AI Service", lifespan=lifespan)
router = APIRouter(prefix="/ai", dependencies=[Depends(verify_internal_key)])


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


app.include_router(router)


@app.get("/health")
def health():
    return {"status": "ok"}
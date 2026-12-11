import secrets
from fastapi import Header, HTTPException
from app.core.config import settings

async def verify_internal_key(x_internal_key: str = Header(...)):
    if not secrets.compare_digest(x_internal_key, settings.internal_api_key):
        raise HTTPException(status_code=401, detail="Unauthorized")
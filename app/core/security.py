import secrets
from fastapi import Header, HTTPException
from app.core.config import settings

async def verify_internal_key(x_internal_key: str | None = Header(None)):
    # Missing and wrong keys both get 401 (before the body is validated).
    if not x_internal_key or not secrets.compare_digest(x_internal_key, settings.internal_api_key):
        raise HTTPException(status_code=401, detail="Unauthorized")
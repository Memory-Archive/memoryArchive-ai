from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    internal_api_key: str
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection_name: str = "memories"
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_version: str = "e5-small-v1"

    # Place recommendations (POST /ai/places/recommend)
    recommender_embedder: str = "tfidf"      # tfidf | sbert | msbert | e5  (tfidf scored best, see docs/recommendations)
    places_path: str | None = None           # default: app/data/places.json

settings = Settings()
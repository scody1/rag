import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    qdrant_path: str = os.getenv("QDRANT_PATH", "local_qdrant")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "voice_rag")
    top_k: int = int(os.getenv("TOP_K", 5))
    hybrid_search: bool = os.getenv("HYBRID_SEARCH", "false").lower() == "true"
    reranking: bool = os.getenv("RERANKING", "false").lower() == "true"
    
    stt_provider: str = os.getenv("STT_PROVIDER", "mock")
    llm_provider: str = os.getenv("LLM_PROVIDER", "mock")
    
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    elevenlabs_api_key: str = os.getenv("ELEVENLABS_API_KEY", "")
    sarvam_api_key: str = os.getenv("SARVAM_API_KEY", "")
    
    class Config:
        env_file = ".env"

settings = Settings()

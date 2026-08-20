import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router as api_router
from app.retrieval.qdrant_client import retriever

app = FastAPI(title="Voice RAG API - HH Goa 2026")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")

@app.on_event("startup")
def startup_event():
    # Make sure Qdrant is connected and the collection exists
    retriever.connect()
    print("Voice RAG API Started Successfully.")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

from fastapi import APIRouter, UploadFile, File
from pydantic import BaseModel
from app.api.rag_pipeline import run_voice_rag, run_text_rag

router = APIRouter()

class TextQuery(BaseModel):
    query: str

@router.post("/query")
async def process_text_query(req: TextQuery):
    result = run_text_rag(req.query)
    return result

@router.post("/voice-query")
async def process_voice_query(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    result = run_voice_rag(audio_bytes)
    return result

@router.get("/health")
async def health_check():
    return {"status": "ok"}

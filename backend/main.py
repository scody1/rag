import os
import time
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from retriever import FastRetriever
from chunker import create_hierarchical_chunks
from groq import Groq
import requests

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mocks and Keys
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "your-elevenlabs-key")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your-groq-key")

# Initialize retriever
retriever = FastRetriever()
groq_client = Groq(api_key=GROQ_API_KEY)

# Index some mock data on startup
@app.on_event("startup")
def startup_event():
    sample_text = "Goa is a state in western India with coastlines stretching along the Arabian Sea. The capital is Panaji. It is known for its beaches and world heritage architecture."
    chunks = create_hierarchical_chunks(sample_text, "Goa Info")
    retriever.index_chunks(chunks)

class ProcessResponse(BaseModel):
    answer: str
    transcription: str
    latency_stt_ms: float
    latency_retrieval_ms: float
    latency_llm_ms: float
    total_latency_ms: float

def transcribe_audio(file_bytes: bytes) -> tuple[str, float]:
    """Uses ElevenLabs/Sarvam (mocked with request) for STT."""
    start = time.time()
    # Mocking actual API call for brevity
    # In production, use requests.post to ElevenLabs API
    time.sleep(0.01) # Simulated network delay
    text = "What is the capital of Goa?"
    latency = (time.time() - start) * 1000
    return text, latency

@app.post("/api/voice-query", response_model=ProcessResponse)
async def process_voice_query(file: UploadFile = File(...)):
    total_start = time.time()
    
    # 1. Speech-to-Text
    audio_bytes = await file.read()
    transcription, stt_latency = transcribe_audio(audio_bytes)
    
    # 2. Retrieval
    retrieval_start = time.time()
    contexts, _ = retriever.retrieve(transcription)
    retrieval_latency = (time.time() - retrieval_start) * 1000
    
    # 3. Answer Generation (Groq for ultra-low latency)
    llm_start = time.time()
    context_text = "\n".join(contexts)
    prompt = f"Answer the user query based ONLY on the context.\nContext: {context_text}\nQuery: {transcription}"
    
    if GROQ_API_KEY == "your-groq-key":
        # Mock LLM generation if no key provided
        time.sleep(0.02)
        answer = "This is a mocked answer. Goa is known for its beautiful beaches!"
    else:
        completion = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=100,
        )
        answer = completion.choices[0].message.content

    llm_latency = (time.time() - llm_start) * 1000
    
    total_latency = (time.time() - total_start) * 1000
    
    return ProcessResponse(
        answer=answer,
        transcription=transcription,
        latency_stt_ms=stt_latency,
        latency_retrieval_ms=retrieval_latency,
        latency_llm_ms=llm_latency,
        total_latency_ms=total_latency
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

import time
from typing import Dict, Any

from app.speech.provider import stt_provider
from app.retrieval.qdrant_client import retriever
from app.generation.provider import llm_provider

def run_voice_rag(audio_bytes: bytes) -> Dict[str, Any]:
    total_start = time.time()
    
    # 1. STT
    transcription, stt_ms = stt_provider.transcribe(audio_bytes)
    
    # 2. Retrieval
    contexts, ret_ms = retriever.retrieve(transcription)
    
    # 3. LLM Generation
    answer, llm_ms = llm_provider.generate(transcription, contexts)
    
    total_latency_ms = (time.time() - total_start) * 1000
    
    sources = [
        {
            "source": c.get("metadata", {}).get("doc_title", "Unknown"),
            "section": c.get("metadata", {}).get("section", "Unknown"),
            "strategy": c.get("metadata", {}).get("strategy", "Unknown")
        } for c in contexts
    ]
    
    return {
        "transcript": transcription,
        "answer": answer,
        "sources": sources,
        "latency": {
            "stt_ms": round(stt_ms, 2),
            "retrieval_ms": round(ret_ms, 2),
            "generation_ms": round(llm_ms, 2),
            "total_ms": round(total_latency_ms, 2)
        }
    }

def run_text_rag(query: str) -> Dict[str, Any]:
    total_start = time.time()
    
    # 1. Retrieval
    contexts, ret_ms = retriever.retrieve(query)
    
    # 2. LLM Generation
    answer, llm_ms = llm_provider.generate(query, contexts)
    
    total_latency_ms = (time.time() - total_start) * 1000
    
    sources = [
        {
            "source": c.get("metadata", {}).get("doc_title", "Unknown"),
            "section": c.get("metadata", {}).get("section", "Unknown"),
            "strategy": c.get("metadata", {}).get("strategy", "Unknown")
        } for c in contexts
    ]
    
    return {
        "transcript": query,
        "answer": answer,
        "sources": sources,
        "latency": {
            "stt_ms": 0,
            "retrieval_ms": round(ret_ms, 2),
            "generation_ms": round(llm_ms, 2),
            "total_ms": round(total_latency_ms, 2)
        }
    }

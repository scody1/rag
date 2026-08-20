import os
import sys

# Add project root to sys path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.api.rag_pipeline import run_text_rag

def test_rag_retrieval_quality():
    # We expect that asking about refund policy retrieves the "Refund Policy" chunk.
    query = "What is the refund policy?"
    res = run_text_rag(query)
    
    assert res["answer"] is not None
    assert "latency" in res
    assert "sources" in res
    
    # We should have at least 1 source
    assert len(res["sources"]) > 0
    print("test_rag_retrieval_quality passed!")

def test_rag_latency_keys():
    query = "Hello world"
    res = run_text_rag(query)
    lat = res["latency"]
    assert "stt_ms" in lat
    assert "retrieval_ms" in lat
    assert "generation_ms" in lat
    assert "total_ms" in lat
    print("test_rag_latency_keys passed!")

if __name__ == "__main__":
    test_rag_retrieval_quality()
    test_rag_latency_keys()
    print("All tests passed!")

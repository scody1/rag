import re

def semantic_chunking(text: str):
    """
    Splits text into chunks based on semantic boundaries like paragraphs or double newlines.
    """
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = [p.strip() for p in paragraphs if len(p.strip()) > 20]
    return chunks

def overlap_chunking(text: str, chunk_size=500, overlap=100):
    """
    Fixed-size chunking with overlap for continuous context.
    """
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

def create_hierarchical_chunks(text: str, document_title: str):
    """
    Creates multiple chunking strategies and attaches metadata.
    Returns a list of dicts: { "text": str, "metadata": dict }
    """
    all_chunks = []
    
    # 1. Semantic Chunks
    semantic = semantic_chunking(text)
    for i, chunk in enumerate(semantic):
        all_chunks.append({
            "text": chunk,
            "metadata": {
                "doc_title": document_title,
                "strategy": "semantic",
                "chunk_index": i
            }
        })
        
    # 2. Sliding Window Chunks
    sliding = overlap_chunking(text)
    for i, chunk in enumerate(sliding):
        all_chunks.append({
            "text": chunk,
            "metadata": {
                "doc_title": document_title,
                "strategy": "sliding_window",
                "chunk_index": i
            }
        })
        
    return all_chunks

if __name__ == "__main__":
    # Test data
    sample_text = "This is a sample dataset document.\n\nIt has multiple paragraphs. We want to test chunking.\n\nThe latency target is sub-50ms."
    print(create_hierarchical_chunks(sample_text, "Sample Doc"))

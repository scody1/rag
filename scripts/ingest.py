import os
import argparse
from pathlib import Path

# Add project root to sys path
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.chunking.strategies import SemanticChunker, RecursiveChunker, StructureAwareChunker
from app.retrieval.qdrant_client import retriever

def load_documents(data_dir: str):
    docs = []
    path = Path(data_dir)
    for file_path in path.rglob("*.md"):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            docs.append({
                "title": file_path.name,
                "content": content
            })
    return docs

def ingest_data(strategy_name="structure"):
    print(f"Starting ingestion using {strategy_name} strategy...")
    docs = load_documents("data/raw")
    
    if strategy_name == "semantic":
        chunker = SemanticChunker()
    elif strategy_name == "recursive":
        chunker = RecursiveChunker(chunk_size=100, overlap=20)
    else:
        chunker = StructureAwareChunker()
        
    all_chunks = []
    for doc in docs:
        chunks = chunker.chunk(doc["content"], doc["title"])
        all_chunks.extend(chunks)
        
    print(f"Generated {len(all_chunks)} chunks total.")
    retriever.index_documents(all_chunks)
    print("Ingestion complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into Qdrant")
    parser.add_argument("--strategy", type=str, default="structure", choices=["semantic", "recursive", "structure"])
    args = parser.parse_args()
    
    ingest_data(args.strategy)

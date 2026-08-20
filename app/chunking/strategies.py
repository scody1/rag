import re
from typing import List, Dict

class ChunkingStrategy:
    def chunk(self, text: str, document_title: str) -> List[Dict]:
        raise NotImplementedError

class SemanticChunker(ChunkingStrategy):
    """
    Groups semantically related sentences. For simplicity without a heavy NLP model,
    we group based on paragraph boundaries (double newline).
    """
    def chunk(self, text: str, document_title: str) -> List[Dict]:
        paragraphs = re.split(r'\n\s*\n', text)
        chunks = []
        for i, p in enumerate(paragraphs):
            p = p.strip()
            if len(p) > 20:
                chunks.append({
                    "text": p,
                    "metadata": {
                        "doc_title": document_title,
                        "strategy": "semantic",
                        "chunk_index": i,
                        "section": f"Paragraph {i+1}"
                    }
                })
        return chunks

class RecursiveChunker(ChunkingStrategy):
    """
    Fixed-size chunking with overlap for continuous context.
    """
    def __init__(self, chunk_size: int = 500, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, document_title: str) -> List[Dict]:
        words = text.split()
        chunks = []
        chunk_idx = 0
        for i in range(0, max(1, len(words) - self.overlap), self.chunk_size - self.overlap):
            chunk_words = words[i:i + self.chunk_size]
            if not chunk_words:
                break
            chunk_text = " ".join(chunk_words)
            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "doc_title": document_title,
                    "strategy": "recursive",
                    "chunk_index": chunk_idx,
                    "chunk_size": len(chunk_text)
                }
            })
            chunk_idx += 1
        return chunks

class StructureAwareChunker(ChunkingStrategy):
    """
    Splits based on headings/markdown boundaries where available.
    """
    def chunk(self, text: str, document_title: str) -> List[Dict]:
        # Split by simple markdown headings or section headers
        sections = re.split(r'(?m)^#{1,4}\s+(.*)$', text)
        chunks = []
        current_heading = "Introduction"
        
        # If the text doesn't start with a heading, the first element is the text before any heading
        if sections and sections[0].strip():
            chunks.append({
                "text": sections[0].strip(),
                "metadata": {
                    "doc_title": document_title,
                    "strategy": "structure",
                    "section": current_heading,
                    "chunk_index": 0
                }
            })
            
        chunk_idx = 1
        for i in range(1, len(sections), 2):
            if i < len(sections):
                current_heading = sections[i].strip()
            content = sections[i+1].strip() if i+1 < len(sections) else ""
            if len(content) > 10:
                chunks.append({
                    "text": content,
                    "metadata": {
                        "doc_title": document_title,
                        "strategy": "structure",
                        "section": current_heading,
                        "chunk_index": chunk_idx
                    }
                })
                chunk_idx += 1
                
        return chunks

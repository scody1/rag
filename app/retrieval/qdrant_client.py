import time
import os
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct, UpdateStatus, Filter, FieldCondition, MatchValue
from typing import List, Dict

from app.config.settings import settings
from app.embeddings.providers import get_embedding_provider

class QdrantRetriever:
    def __init__(self):
        # We will initialize it lazily or on startup
        self.client = None
        self.collection_name = settings.qdrant_collection
        self.embedding_provider = get_embedding_provider()

    def connect(self):
        if self.client is None:
            # Ensure the path exists
            os.makedirs(settings.qdrant_path, exist_ok=True)
            self.client = QdrantClient(path=settings.qdrant_path)
            self._ensure_collection()

    def _ensure_collection(self):
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        if not exists:
            print(f"Creating Qdrant collection: {self.collection_name} with dim {self.embedding_provider.dimension}")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_provider.dimension,
                    distance=Distance.COSINE
                )
            )

    def index_documents(self, chunks: List[Dict]):
        self.connect()
        points = []
        # In a real batching scenario we'd embed in batches
        for i, chunk in enumerate(chunks):
            # generate deterministic or simple integer id
            point_id = hash(chunk["text"]) & ((1<<63)-1) # ensure positive int64
            vector = self.embedding_provider.embed_document(chunk["text"])
            
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={"text": chunk["text"], **chunk["metadata"]}
                )
            )
            
        # Upsert in batches to be safe
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i+batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True
            )
        print(f"Indexed {len(points)} chunks into {self.collection_name}")

    def retrieve(self, query: str, top_k: int = None, hybrid: bool = False) -> tuple[List[Dict], float]:
        self.connect()
        start = time.time()
        top_k = top_k or settings.top_k
        
        # We process query to remove obvious artifacts or whitespace
        clean_query = query.strip()
        
        query_vector = self.embedding_provider.embed_query(clean_query)
        
        # Optional: implement keyword hybrid retrieval if Qdrant local supports sparse vectors. 
        # For this version with local rocksdb, we focus on dense retrieval first,
        # but we add the structure for it.
        
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k
        ).points
        
        retrieval_latency = (time.time() - start) * 1000
        
        # Deduplicate and assemble
        contexts = []
        seen = set()
        for hit in search_result:
            text = hit.payload.get("text", "")
            if text not in seen:
                contexts.append(hit.payload)
                seen.add(text)
                
        return contexts, retrieval_latency

# Singleton
retriever = QdrantRetriever()

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import time

class FastRetriever:
    def __init__(self):
        # In-memory qdrant for lowest latency
        self.client = QdrantClient(":memory:")
        self.collection_name = "rag_chunks"
        # Use a small, ultra-fast embedding model (e.g. all-MiniLM-L6-v2) for latency
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        self.client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )

    def index_chunks(self, chunks):
        points = []
        for i, chunk_data in enumerate(chunks):
            vector = self.encoder.encode(chunk_data["text"]).tolist()
            points.append(
                PointStruct(
                    id=i,
                    vector=vector,
                    payload={"text": chunk_data["text"], **chunk_data["metadata"]}
                )
            )
        self.client.upsert(
            collection_name=self.collection_name,
            wait=True,
            points=points
        )

    def retrieve(self, query: str, limit=3):
        start = time.time()
        query_vector = self.encoder.encode(query).tolist()
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit
        ).points
        latency = (time.time() - start) * 1000  # ms
        
        contexts = [hit.payload["text"] for hit in search_result]
        return contexts, latency

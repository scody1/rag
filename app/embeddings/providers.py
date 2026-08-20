from sentence_transformers import SentenceTransformer
import time
from app.config.settings import settings

class EmbeddingProvider:
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.embedding_model
        print(f"Loading Embedding Model: {self.model_name} ...")
        # Load the model
        try:
            self.model = SentenceTransformer(self.model_name)
        except Exception as e:
            print(f"Failed to load {self.model_name}, falling back to all-MiniLM-L6-v2. Error: {e}")
            self.model_name = 'all-MiniLM-L6-v2'
            self.model = SentenceTransformer(self.model_name)
            
        # Determine embedding dimension
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"Embedding dimension: {self.dimension}")

    def embed_document(self, text: str):
        # We can implement batching if a list is passed, but for now we expect a single text string
        return self.model.encode(text).tolist()

    def embed_query(self, text: str):
        # Specific embedding configuration for query if supported (e.g. bge has instructions, but standard sentence-transformer uses the same encode)
        # BGE models typically don't require prefix for standard dense retrieval unless it's explicitly set. We will use encode.
        return self.model.encode(text).tolist()

# Singleton-like instance for the application to reuse
embedding_provider = None

def get_embedding_provider() -> EmbeddingProvider:
    global embedding_provider
    if embedding_provider is None:
        embedding_provider = EmbeddingProvider()
    return embedding_provider

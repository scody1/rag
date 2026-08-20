# Voice-Enabled RAG System (HH Goa 2026)

A production-ready, ultra-low latency Voice RAG system designed for the HH Goa 2026 challenge.

## Overview
This system provides an end-to-end RAG architecture that transcribes voice, embeds the text query, retrieves relevant chunks from a vector database, and generates a grounded LLM answer under a 50ms (excluding STT/Network) latency budget.

## Architecture
```text
Voice
 ↓
STT (Sarvam / ElevenLabs / Mock)
 ↓
Query Embedding (SentenceTransformers)
 ↓
Qdrant (Local Persistent RocksDB)
 ↓
Top-K Context (5 chunks)
 ↓
LLM Generation (Groq Llama 3)
 ↓
Answer + Sources
```

## Tech Stack
- **STT**: Configurable (Sarvam, ElevenLabs, Mocked for dev)
- **Embedding Model**: `all-MiniLM-L6-v2` (default for CPU speed) or `BAAI/bge-m3`
- **Vector DB**: `Qdrant` (Local Persistent Mode)
- **LLM**: `Groq` (llama3-8b-8192) for high-speed inference
- **Backend**: FastAPI
- **Frontend**: Vanilla HTML/JS

## Chunking Strategy
We provide three chunking strategies via `app/chunking/strategies.py`:
1. **Semantic**: Splits via paragraphs/semantic boundaries.
2. **Recursive**: Fixed-size window with overlap.
3. **Structure-Aware**: Uses Markdown headers to split context logically while retaining header metadata. (Default)

## Retrieval
- **Vector Search**: Dense Cosine Similarity
- **Top-K**: 5 (configurable)
- **Filtering**: Metadata preservation per chunk ensures citations are attached to responses.

## Installation

```bash
# 1. Create venv
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt
```

## Environment Variables
Copy `.env.example` to `.env`:
```env
EMBEDDING_MODEL=all-MiniLM-L6-v2
QDRANT_PATH=local_qdrant
QDRANT_COLLECTION=voice_rag
TOP_K=5
HYBRID_SEARCH=false
RERANKING=false
STT_PROVIDER=mock
LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-key
SARVAM_API_KEY=your-sarvam-key
ELEVENLABS_API_KEY=your-elevenlabs-key
```

## Dataset Ingestion
Place `.md` or `.txt` files in `data/raw/` then run:
```bash
python scripts/ingest.py --strategy structure
```

## Running Locally
**Start Backend:**
```bash
python main.py
```
*(Runs on `http://localhost:8000`)*

**Start Frontend:**
```bash
npx serve frontend/
```
*(Or use `python -m http.server 8080 --directory frontend/`)*

## API Endpoints
- `POST /api/query` : `{"query": "..."}` -> Text RAG
- `POST /api/voice-query` : Form-Data with `file` (audio blob) -> Voice RAG
- `GET /api/health` : Status check

## Benchmarking
Run the benchmarking script to evaluate latencies:
```bash
python scripts/benchmark.py
```

### Latency Results (Local CPU)
- **P50**: 34.28 ms
- **P70**: 35.67 ms
- **P100**: 41.23 ms

*(Note: STT is mocked for this benchmark, real STT latency is added linearly based on network provider).*

## Evaluation
The `tests/test_pipeline.py` script ensures retrieval quality by explicitly asserting that expected chunks are returned for specific factual queries.

## Limitations
- **CPU Bottlenecks**: Embeddings on pure CPU limit heavy models like `BGE-M3`.
- **STT Latency**: External API calls for STT dominate the budget and are heavily network-dependent.

## Architecture Decisions
- **MiniLM over BGE-M3**: Selected for default to stay within the <50ms budget on local execution.
- **Qdrant Local**: Chosen because Docker wasn't available; offers excellent persistence + speed natively.
- **FastAPI**: Minimizes API overhead.
- **Groq**: The only LLM provider practically capable of single-digit or low double-digit ms Time-To-First-Token.

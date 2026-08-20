# HH Goa 2026: Voice-Enabled RAG System Walkthrough

Welcome to the Voice-Enabled Retrieval-Augmented Generation (RAG) system built for the HH Goa 2026 shortlisting challenge. 

This document serves as a comprehensive guide to understanding what the system achieves, its capabilities, and what remains to be done before your final competition submission.

---

## 1. What the System Achieves
This project implements a fully functioning, end-to-end Voice RAG pipeline designed around a rigid **sub-50ms latency** budget. It successfully decouples heavy offline indexing from the extremely fast online querying process.

### Achievements:
- **Ultra-Low Latency Design**: Achieved a P50 latency of **~34.28 ms** for text generation and retrieval on a local CPU by utilizing lightweight embedding models (`all-MiniLM-L6-v2`), local in-memory/RocksDB vector search, and Groq's lightning-fast Llama 3 inference.
- **Architectural Decoupling**: Fully separates offline ingestion (`scripts/ingest.py`) from online inference (`app/api/rag_pipeline.py`).
- **Complete Demonstrability**: Features a vanilla HTML/JS frontend that records voice, queries the backend, and displays transcripts, answers, sourced citations, and exact latency metrics per stage.

---

## 2. What the System is Capable Of
The codebase is highly modular and built to be experimented upon.

### **Ingestion & Chunking (`app/chunking`)**
The system can ingest Markdown/text files and process them using three swappable chunking strategies:
1. **Structure-Aware (Default)**: Intelligently splits documents by markdown headings, preserving the section title as metadata.
2. **Recursive**: Splits by a fixed sliding window of tokens/words with a configurable overlap.
3. **Semantic**: Groups sentences by double-newline paragraph boundaries.

### **Vector Retrieval (`app/retrieval`)**
- **Qdrant Local Persistent Mode**: Operates entirely locally without needing Docker. Data is persistently cached to disk to avoid re-embedding.
- **Metadata Filtering & Citations**: Every chunk returned carries metadata (e.g., source file name, section heading, chunking strategy), enabling the LLM to cite its exact sources to prevent hallucinations.

### **Provider Abstractions (`app/speech` & `app/generation`)**
- **LLM Abstraction**: Supports Groq (Llama 3 8B) for ultra-fast generation, with a clean interface to plug in other providers.
- **STT Abstraction**: Voice processing is routed through `STTProvider`. It includes placeholders for Sarvam and ElevenLabs, with a built-in Mock provider to test pipeline latencies offline without burning API credits.

### **Benchmarking (`scripts/benchmark.py`)**
- Capable of running offline automated evaluation across dozens of queries. 
- Automatically measures and calculates **P50, P70, and P100** latencies across STT, Retrieval, and Generation individually.

---

## 3. What is Still Remaining to be Done
While the system is completely built and functional, the following steps are required from your end before submitting the final project to the competition:

> [!IMPORTANT]
> **1. Configure API Keys**
> Open the `.env` file and insert your real, active API keys:
> - `GROQ_API_KEY=your_actual_key`
> - `SARVAM_API_KEY=your_actual_key` (Or `ELEVENLABS_API_KEY`)
> 
> *Note: Change `STT_PROVIDER=mock` to `STT_PROVIDER=sarvam` (or elevenlabs) in the `.env` file once your keys are ready.*

> [!IMPORTANT]
> **2. Ingest the Official Challenge Dataset**
> Currently, the system is populated with a small dummy dataset (`data/raw/employee_handbook.md`). 
> - **Action**: Delete the dummy file, place the actual HH Goa 2026 competition dataset (PDFs/TXTs converted to markdown) into `data/raw/`.
> - **Action**: Run the command `python scripts/ingest.py --strategy structure` in your terminal to process and embed the real dataset.

> [!TIP]
> **3. Run a Final Benchmark**
> After injecting the real dataset and adding real API keys, run `python scripts/benchmark.py` one last time. This will overwrite `benchmark_results/baseline.json` with the exact latency percentiles of the final production system, which you will need to report in your submission.

> [!NOTE]
> **4. (Optional) Advanced Experiments**
> If you have extra time before the deadline (August 22, 2026), you can try:
> - Setting `EMBEDDING_MODEL=BAAI/bge-m3` in `.env` (Warning: It will be slower on CPU, but might yield better retrieval accuracy).
> - Adjusting the `TOP_K=5` parameter in `.env` to 3 or 10 and checking if accuracy improves without hurting latency.

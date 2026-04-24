# 🧠 RAGas Framework — Groq + ChromaDB + RAGAS Evaluation

> A production-ready **Retrieval-Augmented Generation (RAG)** pipeline powered by **Groq LLaMA**, **ChromaDB** vector search, and **RAGAS** automated quality evaluation.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [Evaluation Metrics](#-evaluation-metrics)
- [Tech Stack](#-tech-stack)

---

## 🔍 Overview

This framework demonstrates a complete RAG pipeline that:

- **Ingests** a local knowledge base (`data/sample.txt`)
- **Embeds** text chunks using `sentence-transformers` (runs locally, no API key needed)
- **Stores** embeddings in a persistent **ChromaDB** vector database
- **Retrieves** semantically relevant chunks at query time
- **Generates** answers via **Groq's LLaMA 3.1** (ultra-fast inference)
- **Evaluates** pipeline quality automatically using **RAGAS** metrics

---

## 🏗️ Architecture

### Visual Overview

```mermaid
flowchart TD
    A[("📄 sample.txt
Knowledge Base")] --> B["📖 load_document()
src/rag.py"]
    B --> C["✂️ RecursiveCharacterTextSplitter
chunk_size=500 · overlap=50"]
    C --> D["🤗 HuggingFace Embeddings
all-MiniLM-L6-v2 · local"]
    D --> E[("🗄️ ChromaDB
Persistent Vector Store
./chroma_db/")]

    E --> F{{"⚙️ main.py
Mode Selector"}}

    F -->|"--query flag"| G["💬 Interactive Mode
User types question"]
    F -->|"default"| H["📋 EVAL_QUESTIONS
4 Ground Truth Q&A pairs"]

    G --> I["🔍 similarity_search
k=3 chunks retrieved"]
    H --> I

    I --> J["⚡ Groq LLaMA 3.1-8b-instant
Temperature = 0.1"]

    J -->|"--query"| K["🖥️ Print Answer
to Terminal"]
    J -->|"default"| L["📊 RAGAS Evaluation"]

    L --> M["✅ Faithfulness"]
    L --> N["✅ Answer Relevancy"]
    L --> O["✅ Context Precision"]
    L --> P["✅ Context Recall"]

    style A fill:#f0f4ff,stroke:#4a6cf7,color:#1a1a2e
    style E fill:#f0f4ff,stroke:#4a6cf7,color:#1a1a2e
    style J fill:#fff4e6,stroke:#f97316,color:#1a1a2e
    style F fill:#fef9c3,stroke:#eab308,color:#1a1a2e
    style L fill:#f0fdf4,stroke:#22c55e,color:#1a1a2e
    style M fill:#f0fdf4,stroke:#22c55e,color:#1a1a2e
    style N fill:#f0fdf4,stroke:#22c55e,color:#1a1a2e
    style O fill:#f0fdf4,stroke:#22c55e,color:#1a1a2e
    style P fill:#f0fdf4,stroke:#22c55e,color:#1a1a2e
```

---

## 🔀 Step-by-step Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                          RAGas Pipeline                             │
└─────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐
  │  sample.txt  │  ← Your Knowledge Base (./data/)
  └──────┬───────┘
         │  load_document()
         ▼
  ┌──────────────────────┐
  │  Text Splitter       │  RecursiveCharacterTextSplitter
  │  chunk_size = 500    │  chunk_overlap = 50
  │  overlap    = 50     │
  └──────────┬───────────┘
             │  split_text()
             ▼
  ┌──────────────────────────────────────┐
  │   HuggingFace Embeddings             │
  │   sentence-transformers/             │
  │   all-MiniLM-L6-v2  (local)         │
  └──────────────┬───────────────────────┘
                 │  embed chunks
                 ▼
  ┌──────────────────────────────────────┐
  │         ChromaDB                     │
  │   Persistent Vector Store            │  ← ./chroma_db/
  │   Collection: ragas_learn            │
  └──────────────┬───────────────────────┘
                 │
    ┌────────────┴──────────────────────────────────────┐
    │                                                   │
    │  QUERY MODE (--query)        EVAL MODE (default)  │
    │                                                   │
    ▼                                                   ▼
┌─────────────┐                             ┌────────────────────┐
│ User Input  │                             │  EVAL_QUESTIONS    │
│  (stdin)    │                             │  (4 Q&A pairs)     │
└──────┬──────┘                             └────────┬───────────┘
       │                                             │
       ▼                                             ▼
┌──────────────────────────────────────────────────────────────┐
│              similarity_search(query, k=3)                   │
│              ChromaDB retrieves top-3 relevant chunks        │
└──────────────────────────┬───────────────────────────────────┘
                           │  contexts[]
                           ▼
┌──────────────────────────────────────────────────────────────┐
│              Groq LLaMA 3.1-8b-instant                       │
│   "Use ONLY the context below. Context: {ctx} Question: {q}" │
│              Temperature = 0.1                               │
└──────────────────────────┬───────────────────────────────────┘
                           │
            ┌──────────────┴──────────────┐
            │                             │
            ▼                             ▼
   ┌─────────────────┐         ┌──────────────────────┐
   │  Print Answer   │         │   RAGAS Evaluation   │
   │  to Terminal    │         │                      │
   └─────────────────┘         │  ● Faithfulness      │
                                │  ● Answer Relevancy  │
                                │  ● Context Precision │
                                │  ● Context Recall    │
                                └──────────────────────┘
```

---

## 📁 Project Structure

```
RAGas/
│
├── 📁 data/
│   └── sample.txt              # Your knowledge base document
│
├── 📁 src/
│   ├── __init__.py
│   ├── config.py               # LLM, embeddings & path configuration
│   ├── rag.py                  # Core RAG logic (load, split, embed, retrieve)
│   └── evaluate.py             # RAGAS evaluation pipeline
│
├── 📁 chroma_db/               # Auto-generated ChromaDB persistent storage
│
├── 📁 .venv/                   # Python virtual environment
│
├── main.py                     # Entry point — query or evaluation mode
├── requirements.txt            # Python dependencies
├── .env                        # API keys (GROQ_API_KEY)
├── .gitignore
└── README.md
```

---

## ✅ Prerequisites

- Python **3.10+**
- A free [Groq API key](https://console.groq.com/) — inference is very fast and free-tier friendly
- Internet connection (first run downloads the embedding model ~90MB)

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd RAGas

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install all dependencies
pip install -r requirements.txt
```

---

## 🔑 Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

> You can get a free key at [console.groq.com](https://console.groq.com/).

All other settings (model name, chunk size, ChromaDB path) live in `src/config.py`.

| Setting           | Value                                    | Description                      |
|-------------------|------------------------------------------|----------------------------------|
| `LLM Model`       | `Llama-3.1-8b-instant`                   | Groq-hosted LLaMA model          |
| `Temperature`     | `0.1`                                    | Near-deterministic outputs       |
| `Embedding Model` | `sentence-transformers/all-MiniLM-L6-v2` | Local, no API key required       |
| `Chunk Size`      | `500` tokens                             | Document splitting size          |
| `Chunk Overlap`   | `50` tokens                              | Context continuity between chunks|
| `Top-K Retrieval` | `3`                                      | Chunks retrieved per query       |

---

## 🚀 Usage

### 1. Run RAGAS Evaluation (default)

Tests the pipeline against 4 ground-truth Q&A pairs and prints a quality report:

```bash
python main.py
```

### 2. Interactive Chat Mode

Chat live with your knowledge base:

```bash
python main.py --query
```

### 3. Rebuild the Vector Database

Forces ChromaDB to re-ingest and re-embed your documents:

```bash
python main.py --rebuild
```

### 4. Rebuild + Chat

```bash
python main.py --rebuild --query
```

---

## 📊 Evaluation Metrics

RAGAS scores all 4 metrics on a scale of **0.0 → 1.0** (higher is better):

| Metric                | What It Measures                                                        |
|-----------------------|-------------------------------------------------------------------------|
| **Faithfulness**      | Is the answer fully grounded in the retrieved context? (no hallucination)|
| **Answer Relevancy**  | Does the answer directly address the user's question?                   |
| **Context Precision** | Are the retrieved chunks actually relevant to the question?             |
| **Context Recall**    | Does the retrieved context cover everything needed to answer correctly? |

**Sample output:**

```
========== RAGAS REPORT ==========
faithfulness          0.92
answer_relevancy      0.87
context_precision     0.85
context_recall        0.89
```

---

## 🛠️ Tech Stack

| Component          | Technology                              |
|--------------------|-----------------------------------------|
| **LLM Inference**  | [Groq](https://groq.com/) — LLaMA 3.1 8B |
| **Embeddings**     | HuggingFace `all-MiniLM-L6-v2` (local) |
| **Vector DB**      | [ChromaDB](https://www.trychroma.com/)  |
| **RAG Framework**  | [LangChain](https://langchain.com/)     |
| **Evaluation**     | [RAGAS](https://docs.ragas.io/)         |
| **Data Layer**     | HuggingFace `datasets`                  |

---

## 📝 License

This project is open source. Feel free to fork and extend it.

---

<div align="center">
  Built with ❤️ using Groq · ChromaDB · LangChain · RAGAS
</div>
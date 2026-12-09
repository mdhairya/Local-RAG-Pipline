# Local RAG Pipeline

A local PDF question-answering pipeline using Hugging Face embeddings, FAISS vector search, and a local text-generation model. Documents, embeddings, and prompts stay on the machine running the pipeline.

## Features

- PDF ingestion from `data/docs/`
- Recursive document chunking with configurable overlap
- Normalized Hugging Face embeddings and persistent FAISS storage
- Retrieval-augmented generation through LangChain
- Environment-based configuration with Pydantic Settings
- Explicit pipeline errors for ingestion and vector-store failures

## Installation

```bash
git clone https://github.com/mdhairya/Local-RAG-Pipline.git
cd Local-RAG-Pipline
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

python -m pip install -e ".[dev]"
```

On Windows PowerShell, use `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"`
after creating the virtual environment. Use that interpreter for the commands below.
Both installation entry points (`pyproject.toml` and `requirements.txt`) use the
same dependency declarations.

Place one or more PDF files in `data/docs/`. The default configuration stores the FAISS index in `data/faiss_index/` inside this repository.

## Usage

Build the index:

```bash
python main.py --ingest
```

Start the local chat loop:

```bash
python main.py --chat
```

Type `exit` or `quit` to stop the chat loop. Closing standard input also exits normally. Ingestion returns a nonzero status when it generates no chunks, and chat returns a nonzero status when the index is missing.

## Configuration

Settings can be overridden with environment variables or a local `.env` file:

| Setting | Default | Purpose |
| --- | --- | --- |
| `EMBEDDING_MODEL_ID` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face embedding model |
| `LLM_MODEL_ID` | `gpt2` | Local text-generation model |
| `CHUNK_SIZE` | `1000` | Maximum chunk size |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `RETRIEVER_K` | `3` | Retrieved chunks per question |

The pipeline validates that chunk size is positive and chunk overlap is non-negative and smaller than the chunk size.

## Architecture

```mermaid
flowchart LR
    PDF[PDF files] --> ING[Ingestion + chunking]
    ING --> EMB[Hugging Face embeddings]
    EMB --> IDX[FAISS index]
    Q[User question] --> RET[Retriever]
    IDX --> RET
    RET --> LLM[Local text-generation model]
    Q --> LLM
    LLM --> A[Answer]
```

## Testing

```bash
python -m pytest -q
```

The tests cover invalid chunk configurations and CLI behavior without downloading documents or model weights. To run the CLI tests without installing the ML dependencies:

```bash
python -m unittest discover -s tests -p "test_cli.py"
```

GitHub Actions runs the full suite on pushes to `main` and pull requests.

## Limitations

- The default `gpt2` model is a simple local baseline, not a chat-optimized instruction model.
- First use downloads model weights from Hugging Face; subsequent runs can use the local cache.
- FAISS persistence uses LangChain's local serialization and should only load indexes created and trusted by you.
- No license file is currently declared.

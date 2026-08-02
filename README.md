# AI Knowledge Worker

A Retrieval-Augmented Generation (RAG) project for exploring an Insurellm knowledge base using LangChain, Chroma, Hugging Face embeddings, and a local or cloud LLM. The project ingests company documents, builds a vector database, and supports question answering over the stored knowledge.

## Overview

This workspace contains a knowledge base of:

- company information
- product descriptions
- employee profiles
- insurance contracts

The project loads these Markdown files into a vector store, chunks them into smaller pieces, and retrieves the most relevant context for user questions. The notebook demonstrates the full pipeline and a Gradio chat interface for interacting with the knowledge base.

## Features

- Document ingestion from the `knowledge-base` directory
- Chunking and embedding using `SentenceTransformers`
- Vector storage with ChromaDB
- Retrieval-based Q&A using a LangChain retriever and LLM
- Local LLM support via Ollama
- Optional OpenAI integration
- Interactive chat UI with Gradio
- Notebook-based exploration and visualization of the vector space

## Project Structure

```text
AI_knowledgeWorker/
├── AI_KnowledgeWorker.ipynb   # Main notebook with dataset loading, indexing, RAG, and visualization
├── main.py                    # Starter entry point
├── pyproject.toml             # Python project metadata and dependencies
├── README.md                  # Project documentation
├── .env                       # Local environment variables (not always committed)
├── knowledge-base/            # Source knowledge documents
│   ├── company/
│   ├── contracts/
│   ├── employees/
│   └── products/
├── vector_db/                 # Persisted Chroma vector database
├── .venv/                     # Virtual environment
├── uv.lock                    # Lockfile if using uv
└── .gitignore
```

## Tech Stack

- Python 3.13+
- LangChain
- ChromaDB
- Hugging Face `all-MiniLM-L6-v2` embeddings
- Ollama / OpenAI chat models
- Gradio
- Plotly and scikit-learn for notebook visualizations

## Prerequisites

Before running the project, make sure you have:

- Python 3.13 or newer
- `uv` or `pip` installed
- Ollama installed if using the local model workflow
- Optional: an OpenAI API key for using OpenAI models

## Setup

1. Clone the repository and open it in your editor.
2. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

Using `pip`:

```bash
pip install -e .
```

Or using `uv`:

```bash
uv sync
```

4. If you plan to use Ollama, make sure the model is available locally:

```bash
ollama pull gpt-oss:20b
```

5. Create a `.env` file if needed for API keys or settings:

```env
OPENAI_API_KEY=your_key_here
```

## Running the Project

### Notebook workflow

Open `AI_KnowledgeWorker.ipynb` and run the cells in sequence. This notebook:

- loads Markdown documents from `knowledge-base`
- splits them into chunks
- embeds them with Hugging Face embeddings
- stores them in Chroma
- runs retrieval + LLM-based answer generation
- launches the Gradio chat interface at the end

### Python entry point

The project includes a simple `main.py` placeholder:

```bash
python main.py
```

This file currently prints a startup message and does not yet contain the full application logic. The actual RAG flow is implemented in the notebook.

## How the RAG Flow Works

1. Documents are discovered under `knowledge-base`.
2. Files are loaded using LangChain document loaders.
3. Text is split into manageable chunks.
4. Each chunk is embedded using a transformer model.
5. Chunks are stored in the Chroma vector database.
6. A user question triggers retrieval of the most relevant chunks.
7. The LLM receives those chunks as context and generates the final answer.

## Notes

- The vector database is persisted in `vector_db/`.
- The notebook uses `MODEL = "gpt-oss:20b"` by default, so Ollama is the intended default runtime.
- The knowledge base contains fictional but structured corporate and product data for a sample insurance-tech company called Insurellm.
- You can change the embedding model or chat model in the notebook as needed.

## Example Questions

- Who is Avery Lancaster?
- What products does Insurellm offer?
- Which contracts are tied to Healthllm?
- What are the main features of Bizllm?
- Who are the key employees in the company?

## License

This project is for educational and demonstration purposes unless otherwise specified.

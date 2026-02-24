# CounselRAG – Contextually-Aware Legal QA

The idea behind CounselRAG: **fine-tuned small LMs** stay small and cheap to run, but often lack breadth. This project augments them with **extra context from a knowledge graph** (plus RAG over your own PDFs) so they get structured legal knowledge at query time and can perform better without scaling up the model.

It’s a legal QA platform that combines **RAG** with a **knowledge graph** to answer legislative and legal questions. It uses:

- **User PDFs** – Chunked, embedded, and stored in a FAISS vector index for retrieval.
- **Structured legal knowledge** – A Neo4j graph built from curated Wikipedia articles (U.S. and international law), with node embeddings for similarity search.

At query time, the app retrieves relevant chunks from your documents and relevant subgraphs from Neo4j, then passes both to an LLM. The intended setup is a **fine-tuned Gemma** model (e.g. `legal-qa-gemma`) run via **Ollama** for RAG + GraphRAG; the UI also lets you pick other Ollama models if you want.

## Architecture

![Architecture](images/architecture.png)

## How it works

1. **One-time setup**
   - **Knowledge graph:** `build_knowledge_graph.py` fetches Wikipedia articles from a fixed list of legal topics, uses an LLM (via Groq) to extract entities and relationships, and writes the graph to Neo4j. Article text is cached under `cache/`.
   - **Graph embeddings:** `embed_knowledge_graph.py` embeds Neo4j document nodes with `sentence-transformers/all-MiniLM-L6-v2` and stores vectors in Neo4j for later retrieval.

2. **When you use the app**
   - You upload PDFs in the Streamlit UI. They are chunked (RecursiveCharacterTextSplitter), embedded with the same MiniLM model, and saved to a local FAISS index (`faiss_index/`).
   - For each question, the system: (a) retrieves top chunks from FAISS (MMR, k=4), (b) uses that context to query the Neo4j vector index for the top 5 nodes and their neighbors, (c) builds a single prompt with both “PDF context” and “Knowledge graph context”, and (d) calls the selected LLM to generate an answer.

## Project layout

| File / folder | Purpose |
|---------------|--------|
| `requirements.txt` | Python dependencies for the app and scripts. |
| `app.py` | Streamlit UI: model choice, PDF upload, chat. Calls `persist_data()` and `prompt()`. |
| `prompt.py` | RAG + KG pipeline: `get_pdf_context()`, `get_full_context()` (Neo4j), prompt template, and LLM calls (Ollama; fine-tuned Gemma for RAG + GraphRAG). |
| `persist.py` | Loads PDFs (and `.txt`) from a folder, chunks them, builds FAISS index, saves to `faiss_index`. |
| `get_context_kg.py` | Neo4j helpers: embed query, vector search for nodes, expand neighbors, return formatted context string. |
| `build_knowledge_graph.py` | Fetch Wikipedia → LLM graph extraction → Neo4j. Requires Groq API key and Neo4j. |
| `embed_knowledge_graph.py` | Batch-embed Neo4j document nodes and store in Neo4j. |
| `fine_tune_gemma.ipynb` | Fine-tune Gemma for legal QA to produce the model used for RAG + GraphRAG (e.g. `legal-qa-gemma` in Ollama). |
| `cache/` | Created by the build script; caches Wikipedia article JSON. |
| `faiss_index/` | Created at runtime; FAISS index of your uploaded documents. |
| `Documents/` | Default folder where the app saves uploaded PDFs. |

## Prerequisites

- **Python 3** (project uses LangChain, Streamlit, FAISS, Neo4j driver, HuggingFace embeddings, etc.).
- **Neo4j** running (e.g. local at `bolt://localhost:7687`). The graph build and embed scripts expect a running instance with credentials you set in the scripts.
- **Groq API key** – Only for building the knowledge graph: `build_knowledge_graph.py` uses it to call an LLM that extracts entities and relationships from Wikipedia text.
- **Ollama** – For running the app: the fine-tuned Gemma model (`legal-qa-gemma`) is used for RAG + GraphRAG. You can also use other Ollama models (e.g. `gemma:2b`, `granite3.3:2b`, `gemma3:4b`) from the UI.

## Setup

1. **Clone and install dependencies**

   Create a venv, then:

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Neo4j**

   In `build_knowledge_graph.py`, `embed_knowledge_graph.py`, and `get_context_kg.py`, set `NEO4J_URI`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD` to your Neo4j instance. Ensure the vector index used in `get_context_kg.py` (e.g. `relevant_entity_embeddings_index`) exists after you run the embed script, or create it as required by your Neo4j version.

3. **Build the knowledge graph (one-time)**

   ```bash
   python build_knowledge_graph.py
   ```

   Set `GROQ_API_KEY` in `build_knowledge_graph.py` (or via env if you add that). This fetches the Wikipedia articles, runs the LLM graph transform, and populates Neo4j.

4. **Embed the graph (one-time)**

   ```bash
   python embed_knowledge_graph.py
   ```

   Embeds Neo4j document nodes and stores vectors so `get_context_kg.py` can do similarity search.

5. **FAISS index path**

   The app and `prompt.py` expect the FAISS index at `faiss_index` (under the current working directory). `persist.py` defines `FAISS_INDEX_PATH` and saves there; ensure `prompt.py` uses the same path (e.g. import from `persist` or define the same constant).

## Running the app

From the project root:

```bash
streamlit run app.py
```

Then:

1. Pick a model in the sidebar (e.g. `legal-qa-gemma` for the fine-tuned Gemma used for RAG + GraphRAG, or another Ollama model).
2. Upload one or more PDFs. They will be chunked and indexed into FAISS (and saved under `Documents/`).
3. Ask questions in the chat. Answers are based on the combined PDF + knowledge-graph context.

You must have at least one PDF uploaded and processed so that a FAISS index exists; otherwise retrieval will fail.

## Demo

![Watch the demo](images/project_demo.gif)

## Fine-tuned Gemma (RAG + GraphRAG)

The model used for RAG + GraphRAG in the app is a **fine-tuned Gemma** (e.g. `legal-qa-gemma`). `fine_tune_gemma.ipynb` walks through fine-tuning Gemma for legal QA (e.g. with Unsloth, datasets, TRL). After training, you export and run the model locally with Ollama and select it in the app.

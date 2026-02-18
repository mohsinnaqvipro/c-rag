# CRAG — Corrective Retrieval-Augmented Generation

A production-grade CRAG pipeline that intelligently combines internal knowledge (PDF documents) with web search when retrieval quality is insufficient. Built with **LangChain** and **LangGraph**.

**Author:** Mohsin Ali — [GitHub](https://github.com/mohsinnaqvipro)

---

## RAG vs CRAG

| Aspect | RAG | CRAG |
|--------|-----|------|
| **Retrieval** | Always uses retrieved docs | Evaluates retrieval quality first |
| **Fallback** | None | Web search when docs are irrelevant |
| **Context** | Raw chunks | Sentence-level filtering & refinement |
| **Use case** | Stable, domain-specific knowledge | Mixed: internal + external, time-sensitive queries |

**CRAG** adds a *corrective* layer: it scores retrieved documents, and if they are insufficient (INCORRECT or AMBIGUOUS), it rewrites the query and fetches from the web. This reduces hallucinations and improves answers for questions outside the knowledge base.

---

## Reference: Corrective Retrieval Augmented Generation - Research Paper

This implementation follows the methodology from the paper **"Corrective Retrieval Augmented Generation"** (Yan et al., arXiv:2401.15884, 2024) by researchers at USTC, UCLA, and Google DeepMind.

### What the Paper Proposes

- **Problem**: RAG relies heavily on retrieval quality. If retrieved documents are irrelevant, the generator can be misled and produce hallucinations.
- **Solution**: CRAG introduces a *retrieval evaluator* that assesses the relevance of retrieved documents and triggers corrective actions based on confidence scores.
- **Three actions** (driven by upper/lower thresholds):
  - **Correct** — At least one doc is highly relevant → use internal knowledge only, with refinement.
  - **Incorrect** — All docs are irrelevant → discard them and use web search instead.
  - **Ambiguous** — Unclear relevance → combine internal knowledge + web search.
- **Knowledge refinement**: A *decompose-then-recompose* algorithm splits documents into sentence-level strips, filters irrelevant ones, and recomposes only the useful parts.
- **Web search**: When retrieval fails, the query is rewritten into search keywords and large-scale web search is used to augment knowledge.

### What This Project Implements

| Paper component | Implementation |
|-----------------|----------------|
| Retrieval evaluator | LLM-based scoring (DocEvalScore) per chunk; verdict from thresholds |
| Correct / Incorrect / Ambiguous | Conditional routing in LangGraph |
| Decompose–filter–recompose | Sentence decomposition, KeepOrDrop filter, recomposition |
| Web search | Tavily API; query rewritten via WebQuery |
| Generator | OpenAI GPT-4o-mini with refined context only |

---

## Architecture

```mermaid
flowchart TD
    START --> retrieve
    retrieve --> eval_each_doc
    eval_each_doc -->|CORRECT| refine
    eval_each_doc -->|INCORRECT or AMBIGUOUS| rewrite_query
    rewrite_query --> web_search
    web_search --> refine
    refine --> generate
    generate --> END
```

### Pipeline Steps

1. **Retrieve** — Fetch top-k chunks from FAISS vector store (PDF documents).
2. **Evaluate** — LLM scores each chunk (0–1). Verdict: CORRECT, INCORRECT, or AMBIGUOUS.
3. **Route** — CORRECT → use internal docs only. INCORRECT/AMBIGUOUS → rewrite query and web search.
4. **Refine** — Decompose context into sentences, filter irrelevant ones (LLM), recompose.
5. **Generate** — Answer from refined context only.

---

## Technologies

| Component | Technology |
|-----------|------------|
| Framework | LangGraph (state machine, conditional routing) |
| LLM & Embeddings | LangChain, OpenAI (GPT-4o-mini, text-embedding-3-large) |
| Vector Store | FAISS (in-memory) |
| Document Loader | PyPDFLoader (LangChain Community) |
| Text Splitting | RecursiveCharacterTextSplitter |
| Web Search | Tavily Search API |
| Structured Output | Pydantic (KeepOrDrop, DocEvalScore, WebQuery) |

---

## Setup

### 1. Clone & Install

```bash
git clone <repo-url>
cd CRAG
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Environment Variables

Copy `.env.example` to `.env` and add your keys. Do **not** commit `.env`:

```env
# Required
OPENAI_API_KEY=your_openai_key
TAVILY_API_KEY=your_tavily_key

# Optional (defaults shown)
OPENAI_MODEL=gpt-4o-mini
```

| Variable | Required | Where to get |
|----------|----------|--------------|
| `OPENAI_API_KEY` | Yes | [OpenAI Platform](https://platform.openai.com/api-keys) |
| `TAVILY_API_KEY` | Yes | [Tavily](https://tavily.com/) — AI search API |
| `OPENAI_MODEL` | No | Default: `gpt-4o-mini` |

### 3. Documents

Place PDF files in `./documents/`. The notebook loads `book1.pdf`, `book2.pdf`, `book3.pdf` by default. Adjust paths in `main.ipynb` if needed.

---

## Running

```bash
# Option 1: Jupyter
jupyter notebook main.ipynb

# Option 2: Script (if using run_notebook.sh)
./run_notebook.sh
```

Run all cells in order. The last cell invokes the pipeline with a sample question.

---

## Project Structure

```
CRAG/
├── main.ipynb          # Main pipeline (load, retrieve, eval, refine, generate)
├── documents/          # PDF files for internal knowledge
├── requirements.txt
├── .env.example        # Template for env vars (copy to .env)
├── .env                # Your API keys (create from .env.example, do not commit)
└── README.md
```

---

## License

MIT

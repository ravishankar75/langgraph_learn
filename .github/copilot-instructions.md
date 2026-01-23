# Copilot instructions for langgraph-learn

A lightweight Python scaffold for experimenting with LangChain and LangGraph. The codebase integrates with HuggingFace LLMs (via `ChatHuggingFace` + `HuggingFaceEndpoint`) and Tavily search API.

## Architecture & Package Responsibility

The `src/` layout enforces clear separation:
- **`src/agents/`** – Agent orchestration and composition logic. Expose `create_*` factory functions for reusability.
- **`src/graphs/`** – LangGraph graph definitions (nodes, edges, conditionals). Expose `build_*` functions that return compiled StateGraph instances.
- **`src/tools/`** – Pure utility functions and helpers (no LLM calls). State management helpers, validation, formatting.
- **`src/main.py`** – Entrypoint for quick tests. Current example demonstrates `ChatHuggingFace` with `HuggingFaceEndpoint` and `TavilySearch` tool invocation.

**Key principle:** Do not create top-level packages outside `src/`. Use only these three directories; empty directories are acceptable during development.

## Dependencies & External Services

**Core dependencies (Python ≥ 3.12):**
- `langchain` – LLM abstractions and message types
- `langchain-huggingface` – HuggingFace integration (LLM endpoints, embeddings)
- `langchain-tavily` – Tavily search tool integration
- `langgraph` – State machine graph orchestration
- `python-dotenv` – Environment variable loading from `.env`

**Configuration pattern:** Services requiring API keys (HuggingFace, Tavily) read credentials from environment. Add API keys to `.env` at repo root; `load_dotenv()` is called early in workflows. Never hardcode secrets.

## Current Implementation Pattern

Study `src/main.py` for the established pattern:
1. **LLM initialization:** `HuggingFaceEndpoint(repo_id="...")` wraps the model endpoint. Currently uses Mistral-7B.
2. **Chat abstraction:** `ChatHuggingFace(llm=endpoint)` provides LangChain Message protocol (`invoke()` with list of messages).
3. **Tool integration:** `TavilySearch(max_results=3)` follows LangChain runnable interface (`.invoke({"query": "..."})` returns structured results).

Replicate this pattern when adding new agents or tools.

## Developer Workflow

```bash
# Setup
python -m venv .venv
source .venv/bin/activate  # or `\.venv\Scripts\activate` on Windows
pip install -e .

# Quick tests
python src/main.py

# Dependencies updates
# Edit pyproject.toml, then reinstall
pip install -e .
```

## Code Patterns & Conventions

- **Imports:** Use absolute imports from `src` packages. E.g., `from agents.my_module import create_*`.
- **Factory functions:** All public module exports should follow naming `create_*()` or `build_*()` for consistent discoverability.
- **Message handling:** Use `langchain.messages` classes (`HumanMessage`, `SystemMessage`, `AIMessage`). Maintain message lists for context.
- **Ruff formatting:** Enforced via `pyproject.toml` (88 chars, double quotes, Python 3.12 syntax).

## What Not to Change Without Reason

- Do not reorganize `src/` subdirectories without updating import paths.
- Do not add large transitive dependencies; prefer minimal, focused additions and document in `pyproject.toml`.
- Do not hardcode model names or API keys—always read from configuration.

## Testing & CI

Currently no test suite or CI pipeline. If adding tests:
- Create `tests/` at repo root
- Use `pytest` as the test runner
- Update CI workflows if added

## Files Worth Checking First

- [pyproject.toml](pyproject.toml) – Dependencies, Python version requirement, Ruff config
- [src/main.py](src/main.py) – Working example of HuggingFace + Tavily integration
- `src/agents/`, `src/graphs/`, `src/tools/` – Extension points (currently empty, awaiting implementations)

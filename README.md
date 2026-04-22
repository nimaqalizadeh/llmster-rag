# llmster-rag

Minimal RAG over markdown files using [LM Studio](https://lmstudio.ai) as a local LLM API server.

## Setup

1. Start the LM Studio server:
   ```
   lms server start
   ```
2. Pull a chat model and an embedding model:
   ```
   lms get openai/gpt-oss-20b
   lms get text-embedding-nomic-embed-text-v1.5
   ```
3. Sync the uv environment:
   ```
   uv sync
   ```

## Usage

Ingest a markdown file:
```
uv run main.py add path/to/notes.md
```

Chat against ingested content:
```
uv run main.py chat
```

Clear the local vector store:
```
uv run main.py reset
```

## Config (env vars)

| Variable | Default |
| --- | --- |
| `LMSTUDIO_BASE_URL` | `http://localhost:1234/v1` |
| `CHAT_MODEL` | `openai/gpt-oss-20b` |
| `EMBED_MODEL` | `text-embedding-nomic-embed-text-v1.5` |
| `STORE_PATH` | `store.json` |

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from openai import OpenAI

BASE_URL = os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "openai/gpt-oss-20b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5")
STORE_PATH = Path(os.environ.get("STORE_PATH", "store.json"))

CHUNK_WORDS = 250
CHUNK_OVERLAP = 40
TOP_K = 4

client = OpenAI(base_url=BASE_URL, api_key="lm-studio")


def load_store() -> dict:
    if STORE_PATH.exists():
        return json.loads(STORE_PATH.read_text())
    return {"documents": []}


def save_store(store: dict) -> None:
    STORE_PATH.write_text(json.dumps(store))


def chunk_text(text: str) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = CHUNK_WORDS - CHUNK_OVERLAP
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + CHUNK_WORDS]))
        if i + CHUNK_WORDS >= len(words):
            break
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def cmd_add(path: str) -> None:
    p = Path(path)
    if not p.exists():
        sys.exit(f"file not found: {path}")
    chunks = chunk_text(p.read_text())
    if not chunks:
        sys.exit(f"no content in {path}")
    print(f"embedding {len(chunks)} chunks from {p.name}...")
    vectors = embed(chunks)
    store = load_store()
    for text, vec in zip(chunks, vectors):
        store["documents"].append({"source": str(p), "text": text, "embedding": vec})
    save_store(store)
    print(f"added {len(chunks)} chunks. total in store: {len(store['documents'])}")


def retrieve(query: str, k: int = TOP_K) -> list[dict]:
    store = load_store()
    if not store["documents"]:
        return []
    q = np.array(embed([query])[0])
    mat = np.array([d["embedding"] for d in store["documents"]])
    sims = mat @ q / (np.linalg.norm(mat, axis=1) * np.linalg.norm(q) + 1e-10)
    top = np.argsort(-sims)[:k]
    return [store["documents"][i] for i in top]


def cmd_chat() -> None:
    system = (
        "You are a helpful assistant. Answer using the provided context. "
        "If the context does not contain the answer, say you don't know."
    )
    history: list[dict] = [{"role": "system", "content": system}]
    print("chat started. type 'exit' to quit.\n")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        docs = retrieve(question)
        context = "\n\n---\n\n".join(d["text"] for d in docs) or "(no documents indexed)"
        augmented = f"Context:\n{context}\n\nQuestion: {question}"
        history.append({"role": "user", "content": augmented})

        stream = client.chat.completions.create(
            model=CHAT_MODEL, messages=history, stream=True
        )
        print("bot> ", end="", flush=True)
        reply = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            reply += delta
            print(delta, end="", flush=True)
        print("\n")

        history[-1] = {"role": "user", "content": question}
        history.append({"role": "assistant", "content": reply})


def cmd_reset() -> None:
    if STORE_PATH.exists():
        STORE_PATH.unlink()
    print("store cleared.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal RAG over markdown via LM Studio.")
    sub = parser.add_subparsers(dest="command", required=True)
    add_p = sub.add_parser("add", help="ingest a markdown file")
    add_p.add_argument("path")
    sub.add_parser("chat", help="start an interactive chat")
    sub.add_parser("reset", help="clear the store")
    args = parser.parse_args()
    {"add": lambda: cmd_add(args.path), "chat": cmd_chat, "reset": cmd_reset}[args.command]()


if __name__ == "__main__":
    main()

# Changelog

## 0.2.0

- Move from Poetry to uv, on Python 3.13 (3.12 or newer). See `docs/adr/uv_migration_adr.md`.
- Update LangChain to 1.x, LightRAG to 1.x, pymilvus to 3.0, pandas to 3.x and numpy to 2.x.
- PyTorch and Transformers are now optional extras: `cpu` and `cuda`.
- Remove `langchain-chroma`, `aioboto3`, `ollama` and `cython`, which no code used.
- `/hello` uses a prompt of this repository. The LangChain hub prompt it downloaded at start-up is refused by current
  `langsmith`, which stopped the server.
- LightRAG: open and close the storages, and raise when a document fails.

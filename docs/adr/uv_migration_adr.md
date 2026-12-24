# Move from Poetry to uv, with PyTorch as an extra

Status: accepted, 2026-12-23

## Context

The Poetry environment took 6.4 GB, mostly PyTorch and its CUDA packages. Nothing in `app/` imports `torch` or `transformers`; only LightRAG 0.0.8 did. Projects should run on Python 3.12 or newer and share library versions, so that uv can share the installed files between them.

## Decision

- uv owns the environment and the lockfile. Python 3.13 is pinned; 3.12 is allowed.
- `torch` and `transformers` are optional: `--extra cpu` or `--extra cuda`.
- `langchain-chroma`, `aioboto3`, `ollama` and `cython` are removed, because no code uses them.
- `graspologic` is excluded. Its newest release needs `numpy<2` and Python below 3.13. `nano-graphrag` imports it only in `NetworkXStorage`, and this app uses Neo4j.
- The `/hello` prompt lives in `app/prompts/assumption_checker.py`. `langsmith` 0.18 refuses public hub prompts by default, because their author can change them.

## Alternatives

- Keep PyTorch as a normal dependency: several GB for code that does not use it.
- Stay on Python 3.12 with `numpy<2` to keep `graspologic`: this blocks current pandas and shared versions.
- Allow the public prompt with `dangerously_pull_public_prompt`: the server would still need the network at start-up and trust someone else's text.

## Consequences

- Code that uses `NetworkXStorage` does not work until `graspologic` supports `numpy` 2.
- `hnswlib` is compiled during the install, so a C++ compiler is needed.
- `pymilvus` 3.0 is recommended for Milvus server 3.0, and `docker-compose.yml` runs 2.4.14. The server upgrade is separate work: back up first, then go through 2.5.16 and 2.6.

## Verification

Import of every module in `app/`, and offline checks with fake models: server pages, LangServe, Milvus Lite, LightRAG insert, query and failure, and `nano-graphrag` construction. Not run: Docker build, `hnswlib` compilation and live services.

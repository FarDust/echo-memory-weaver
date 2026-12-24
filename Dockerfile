FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HNSWLIB_NO_NATIVE=1

# nano-graphrag needs hnswlib, which is published only as C++ source
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

COPY ./pyproject.toml ./uv.lock ./README.md ./

COPY ./package[s] ./packages

RUN uv sync --locked --no-dev --no-install-project

COPY ./app ./app

RUN uv sync --locked --no-dev --no-editable

FROM python:3.13-slim

# OpenMP runtime for the compiled hnswlib
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

COPY --from=builder /code/.venv ./.venv

COPY ./package[s] ./packages

COPY ./app ./app

ENV PATH="/code/.venv/bin:$PATH"

EXPOSE 8080

CMD exec uvicorn app.server:app --host 0.0.0.0 --port 8080

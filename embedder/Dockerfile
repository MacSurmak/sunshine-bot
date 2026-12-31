# On-demand local CPU embedding sidecar (~18 MB RAM idle; loads GGUF per request
# in a short-lived llama-embedding subprocess so the OS reclaims 100% of RAM immediately).
FROM ghcr.io/ggml-org/llama.cpp:full@sha256:ba48ffe5fc87f1d6810a4c918f07211c945b18c1bbb1dafd69428349a3feca80

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY server.py /srv/server.py

ENV EMBEDDER_HOST="0.0.0.0" \
    EMBEDDER_PORT="8090" \
    EMBEDDER_MODEL_PATH="/models/Qwen3-Embedding-4B-Q4_K_M.gguf" \
    EMBEDDER_THREADS="4" \
    EMBEDDER_BIN="/app/llama-embedding" \
    LD_LIBRARY_PATH="/app" \
    PYTHONUNBUFFERED="1"

EXPOSE 8090
ENTRYPOINT ["python3", "/srv/server.py"]

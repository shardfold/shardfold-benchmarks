FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates util-linux zstd=1.5.7+dfsg-1+deb13u1 lz4=1.10.0-4 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/bench
ENV PATH="/opt/bench/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ENV PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
WORKDIR /kit
COPY requirements.lock .
RUN pip install --no-cache-dir --no-deps 'torch==2.10.0+cpu' --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.lock \
    && pip check \
    && python -c "import zipnn, psutil"

COPY run.py run_memory_linux.py models.json prefetch.py quick_smoke.py repro_container.py ./
# Keep Hugging Face progress visible when Docker stdout/stderr are piped.
ENV TQDM_POSITION=-1
CMD ["python", "run_memory_linux.py", "--cache", "/bench/checkpoints", "--results", "/bench/results"]

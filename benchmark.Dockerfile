FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
RUN apt-get update && apt-get install -y --no-install-recommends build-essential util-linux ca-certificates zstd=1.5.7+dfsg-1+deb13u1 lz4=1.10.0-4 && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/bench
ENV PATH="/opt/bench/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r /tmp/requirements.lock && python -c "import zipnn, psutil"

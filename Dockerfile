FROM python:3.11-slim

WORKDIR /code

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/code/hf_cache \
    PORT=7860 \
    HOST=0.0.0.0

# libgl1 and libglib are required by PyMuPDF on Debian slim.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /code/requirements.txt
# The default PyPI torch wheel pulls CUDA libraries. This API runs on CPU.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && python -c "import torch; open('/tmp/constraints.txt','w').write('torch==%s\n' % torch.__version__); assert torch.version.cuda is None, torch.__version__" \
    && pip install --no-cache-dir --upgrade -r /code/requirements.txt -c /tmp/constraints.txt \
    && python -c "import torch; assert torch.version.cuda is None, torch.__version__"

COPY download_models.py /code/download_models.py
RUN python download_models.py

# Runtime packages only. routes/, tests/, and offline index scripts stay out of the image.
COPY main.py /code/main.py
COPY ingestion /code/ingestion
COPY graph /code/graph
COPY workflows /code/workflows
COPY static /code/static

RUN python -c "import main, ingestion, graph, workflows"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','7860'))" || exit 1

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --limit-concurrency 8"]

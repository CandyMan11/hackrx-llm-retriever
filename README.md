---
title: PolicyPilot — HackRx RAG
emoji: 📋
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# PolicyPilot — Insurance Policy Q&A

HackRx 6.0 RAG system: answer questions about insurance policy PDFs, grounded in document context only. Powered by **Groq** + FastAPI.

| | |
|---|---|
| **Web UI** | https://shwetgaur-policy-pilot.hf.space/ |
| Health | `GET /health` |
| UI API | `POST /api/v1/hackrx/ui-run` |
| Hackathon API | `POST /api/v1/hackrx/run` (Bearer auth) |

## Deploy on Hugging Face (from GitHub)

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. **Space name:** `policy-pilot`
3. **SDK:** Docker
4. **Create Space from a GitHub repo** → `shwetgaur/hackrx-llm-retriever`
5. **Settings → Secrets:** add `GROQ_API_KEY` (required), `HACKATHON_API_KEY` (optional)

## Local setup

```bash
python -m venv .venv
.\.venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env       # add GROQ_API_KEY
uvicorn main:app --reload --port 8000
```

Open **http://127.0.0.1:8000/** for the web UI.

## Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Yes | [Groq console](https://console.groq.com/keys) |
| `GROQ_MODEL` | No | Default: `llama-3.1-8b-instant` |
| `HACKATHON_API_KEY` | No | Bearer token for `/api/v1/hackrx/run` |

## API example

```bash
curl -X POST https://shwetgaur-policy-pilot.hf.space/api/v1/hackrx/run \
  -H "Authorization: Bearer YOUR_HACKATHON_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "documents": "https://raw.githubusercontent.com/shwetgaur/hackrx-llm-retriever/main/docs/HDFHLIP23024V072223.pdf",
    "questions": ["What is the waiting period for pre-existing diseases?"]
  }'
```

## Stack

- FastAPI + FAISS retrieval
- Groq LLM (`langchain-groq`)
- Sentence-transformers embeddings
- Docker on Hugging Face Spaces (port 7860)

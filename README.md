# Multilingual Fact-Checker & Rumor Tracker

Cross-lingual claim verification and rumor clustering across **English**, **Tamil (தமிழ்)**, and **Hindi (हिन्दी)** using **multilingual sentence embeddings** (`intfloat/multilingual-e5-small`), **FAISS** vector search, **FastAPI**, and live RSS/Wikipedia evidence retrieval.

---

## Project Structure

```text
Multilingual-Fact-Checker/
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── backend/
│   ├── main.py
│   ├── model.py
│   ├── faiss_search.py
│   ├── database.py
│   └── verdict.py
│
├── data/
│   └── verified_facts.json
│
├── telegram_bot.py
├── Dockerfile
└── requirements.txt
```

---

## Setup & Running Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Open your browser:
- **Web App:** http://127.0.0.1:8000/
- **API Swagger Docs:** http://127.0.0.1:8000/docs

### Optional: Run the Telegram Bot

1. Create a bot token via `@BotFather` on Telegram.
2. Copy `.env.example` to `.env` and set `TELEGRAM_BOT_TOKEN`.
3. In a second terminal (while FastAPI is running on port `8000`):
   ```powershell
   .\.venv\Scripts\python.exe telegram_bot.py
   ```
   Supported commands: `/start`, `/help`, `/check <claim>`, `/trending`, or send/forward any claim directly in English, Tamil, or Hindi.

### Run with Docker (One-Command / Cloud Deployment)

```powershell
docker build -t multilingual-fact-checker .
docker run -p 8000:8000 multilingual-fact-checker
```

Then open **http://localhost:8000/** (works cleanly on Render, Railway, or Hugging Face Spaces via `$PORT`).

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health, embedding model, and DB totals |
| `POST` | `/check-claim` | Verify claim across EN/TA/HI via FAISS + optional live RSS/Wikipedia fallback |
| `GET` | `/facts` | List stored verified fact-checks |
| `POST` | `/facts` | Add a verified fact-check, update FAISS, and promote matching clusters |
| `GET` | `/clusters` | List cross-lingual rumor clusters |
| `GET` | `/clusters/{cluster_id}` | Inspect all language variants inside a rumor cluster |
| `GET` | `/claims/recent` | View all recently tracked claims |
| `GET` | `/analytics` | Verdict, language, channel, and daily timeline stats |
| `POST` | `/ingest-live` | Sync fresh fact-checks from Alt News & Google News Fact-Check RSS |

## Running Tests & Cross-Lingual Benchmark

```powershell
pytest -v
python -m tests.benchmark
```

Observed results across 24 balanced English/Tamil/Hindi cases (`intfloat/multilingual-e5-small` + FAISS):
- **Verdict Accuracy:** `95.83%` (`100%` English, `100%` Hindi, `87.50%` Tamil)
- **Match Precision / Recall / F1:** `100.00% / 94.44% / 97.14%` (`TP=17, FP=0, FN=1, TN=6`)
- **Cluster Purity / Merge Rate:** `100.00%` purity (`11/11`) / `85.71%` cross-lingual merge (`6/7`)
- **Inference Latency:** `61.41 ms` mean / `74.33 ms` p95 on CPU

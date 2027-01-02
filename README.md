<div align="center">

# LangGraph PDF RAG Workflow

**Ask your documents, cite every answer — and turn Arabic text into an audiobook.**

A production-style PDF question-answering assistant built with **LangGraph**. It answers from your
PDFs with file and page citations, reads scanned pages with **local OCR**, pauses to ask your
permission before any web search, and ships with user accounts, a multi-PDF library, a
GPU-accelerated Arabic **audiobook generator**, and Docker deployment.

</div>

---

## Highlights

- 🧠 **Grounded answers with citations** — answers cite real file names and page numbers; the model
  cannot invent a source.
- 🔎 **Human-approved web fallback** — when your PDFs can't answer, the graph `interrupt()`s and asks
  *you* before sending any query to Tavily.
- 👥 **User accounts + multi-PDF library** — sign in, upload your own PDFs, tick which to search;
  every account and index is isolated.
- 🖼️ **Local OCR for scans** — image-only PDFs are read on your machine with Tesseract; no pages
  leave the server.
- 🎧 **Arabic audiobook (SILMA TTS)** — diacritize with Tashkeel-v4, clone a voice, export resumable
  MP3 hours. GPU-gated.
- 🧪 **87 offline tests** — no API keys, network, GPU, or even ffmpeg required (fakes everywhere).
- 🐳 **Docker** — CPU app with optional GPU profile for the audiobook, plus Caddy HTTPS.

Two interfaces share the same graph and runtime:

| Interface | Run it with | Notes |
|---|---|---|
| **Streamlit web app** | `streamlit run streamlit_app.py` | accounts, multi-PDF library, audiobook workspace |
| **Terminal CLI** | `python cli.py` | single-PDF chat, one-shot questions, live `--checks` |

![Workflow](workflow.png)

---

## Quick start

```bash
# 1. install
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-app.txt

# 2. configure keys
cp .env.example .env                 # fill in GOOGLE_API_KEY and TAVILY_API_KEY

# 3. launch
streamlit run streamlit_app.py
```

Open <http://localhost:8501>, **create an account**, and **Add sample.pdf** (or upload your own) to
start asking questions.

### Terminal CLI

```bash
python cli.py                          # interactive chat
python cli.py "When was the telescope launched?"
python cli.py "When was the telescope launched?" --pdf mynotes.pdf
python cli.py --checks                 # live acceptance checks (uses API credit)
```

### Arabic audiobook

```bash
pip install -r requirements-audiobook.txt   # on a GPU host
python cli.py --audiobook book.txt \
             --voice ref.wav \
             --voice-text "نص مرجعي" \
             --out audiobook_out
```

In the web app, switch the sidebar workspace to **Audiobook** and paste Arabic text.

---

## The workflow

The graph (in `rag_workflow/graph.py`) runs these steps:

```
rewrite → retrieve → grade → (answer_from_pdf | ask_user → web_search)
```

- **rewrite** turns follow-ups into standalone questions.
- **retrieve** fetches the top `top_k` chunks with file + page numbers (scans your selected PDFs).
- **grade** uses structured output and requires supporting excerpts before it answers "yes".
- **answer_from_pdf** cites only *real* retrieved pages (`file, page N`).
- **ask_user** pauses with `interrupt()` — nothing is searched yet.
- **web_search** runs only after you approve, then cites real result URLs.

Every answer is labelled **PDF**, **Web**, or **None**.

---

## OCR for scanned PDFs

Text PDFs are read directly; pages with too little text are rendered and OCRed locally with
Tesseract. Set languages like `eng+ara`, the DPI, and the per-PDF page limit in
`rag_workflow/config.py`. OCR results are cached, keyed by PDF content + OCR settings.

---

## Required keys (all optional except two)

| Variable | Used for | Where |
|---|---|---|
| `GOOGLE_API_KEY` | Gemini LLM + embeddings | https://aistudio.google.com/apikey |
| `TAVILY_API_KEY` | Web search (only after you approve) | https://app.tavily.com |
| `HF_TOKEN` *(optional)* | Arabic audiobook (Tashkeel + SILMA) | https://huggingface.co/settings/tokens |
| `SIGNUP_CODE` *(optional)* | Gate account creation | set in `.env` |

Keys are read on the server and never shown in the browser. Missing keys show a setup screen in the
app; the CLI prompts or prints a clear error.

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 87 passed, no keys / network / GPU / ffmpeg
```

Fakes replace Gemini, Tavily, embeddings and the TTS/diacritizer, so the whole suite — graph
routing, citations, accounts, multi-PDF isolation, the Streamlit UI via `AppTest`, and the
audiobook pipeline — runs fully offline.

---

## Docker

```bash
cp .env.example .env             # fill in the keys
docker compose up -d --build     # http://localhost:8501 (this computer only)

# public server with HTTPS (set DOMAIN + SIGNUP_CODE in .env):
docker compose --profile public up -d --build

# GPU audiobook build (needs NVIDIA GPU):
docker compose --profile gpu --build up -d
```

Accounts, Chroma indexes and OCR cache live in the `app-data` volume (`/data`), so they survive
restarts and rebuilds.

---

## Project layout

| Path | Purpose |
|---|---|
| `rag_workflow/web_app.py` | Streamlit UI: chat, accounts, multi-PDF sidebar, audiobook workspace |
| `rag_workflow/cli.py` → `cli.py` | Terminal interface and live acceptance checks |
| `rag_workflow/graph.py` | Typed state, prompts, graph nodes and the compiled workflow |
| `rag_workflow/pdf.py` | Page loading, local OCR, chunking and Chroma retrieval |
| `rag_workflow/accounts.py` | SQLite accounts: salted password hashing, login lockout, sign-up code |
| `rag_workflow/library.py` | Per-user multi-PDF library with per-file citations |
| `rag_workflow/audiobook/` | Arabic TTS pipeline (diacritizer, chunking, resume, MP3 export) |
| `rag_workflow/config.py` | One settings dataclass shared by both interfaces |
| `rag_workflow/providers.py` | Gemini / Tavily factories (kept out of offline tests) |
| `tests/` | 87 offline tests using fake models |
| `Dockerfile`, `docker-compose.yml` | CPU + GPU deployment |

---

## Limits & notes

- The **web app** uses accounts + a multi-PDF library; the **CLI** works on a single fixed PDF
  (use `--pdf`).
- Chat state is in memory; refreshing signs you out but keeps your PDFs, accounts and indexes in
  `data/`.
- Web chat uses an in-memory thread checkpointer — switch to a persistent one for production.
- The **audiobook** needs a GPU, `HF_TOKEN` and ffmpeg. ClArTTS voice audio is **CC BY 4.0** — credit
  the voice and label the audio as AI-generated.

---

<div align="center">

Built with Python, **LangGraph**, LangChain, Chroma, Streamlit, Tesseract and SILMA TTS.

</div>

# LegalAI-RAG

**Document intelligence for legal files.** Upload a contract, lease, court order or ID document and LegalAI reads it, answers questions about it with citations, writes a structured brief, and checks it for completeness. Answers are grounded in the document itself and in a FAISS index of ~181,000 Indian legal texts (judgments, statutes and legal FAQs).

**Live demo:** https://saumyakumar-legalai-rag.hf.space

> LegalAI is a research and productivity tool. It does not give legal advice; have a qualified lawyer review anything you rely on.

---

## What it does

| Mode | What you get |
|---|---|
| **Chat** | Ask anything about the uploaded document. Answers lead with the direct answer, cite their sources inline (`[Doc]`, `[D1]`, `[P1]`), and show a sources panel. Follow-up questions keep the conversation context. Works without a document too, against the legal index. |
| **Brief** | A case-file style summary: document profile, parties and roles, key sections, obligations by party, financial terms, dates timeline, legal implications, risk flags, and anything missing or unclear. Nothing is guessed: fields the document does not state are left out. |
| **Verify** | A completeness check tailored to the document type. Contracts and leases are checked for execution formalities and substantive clauses (including India-specific stamp duty and registration rules). Issued documents such as PAN and Aadhaar are checked for their standard fields instead. Every finding quotes the document, and quotes that cannot be found in the text are automatically downgraded. Includes a weighted score, issues with recommendations, and related precedents. |

### Highlights

- **Reads almost anything**: PDF, DOCX, TXT and images. Scanned PDFs and photos are transcribed by an AI vision model (Hindi and English), with Tesseract and EasyOCR as local fallbacks.
- **Hallucination guards**: evidence quotes are verified against the document text; precedents the answer did not use are marked as such; the model is instructed never to invent sections or case law.
- **Deterministic ID checks**: PAN format and holder-type validation, and the Aadhaar Verhoeff checksum, run in code rather than relying on the model.
- **Document-type awareness**: a CV is reported as "not a legal instrument" instead of receiving a misleading score; an ID card is not judged as if it were a contract.
- **Resilient**: transient network failures are retried, and if the AI service is unavailable Verify falls back to rule-based checks.
- **Clean UI**: single-page app with chat history (export/import), light and dark themes, no build step.

---

## How it works

```
upload ─► text extraction (PyMuPDF → PyPDF2 → pdfminer → vision OCR → Tesseract/EasyOCR)
       ─► chunking (500 chars, 100 overlap)
       ─► embeddings: intfloat/multilingual-e5-large (1024-d)

question ─► short document (≤ 24k chars): sent whole
            long document: top matching chunks
         ─► FAISS search over the legal index (filtered for empty / duplicate entries)
         ─► LLM (gpt-4.1-mini via AIPipe) writes a cited answer
```

Verify runs the AI review and the precedent search in parallel, then cross-checks the AI's findings against the document text and the rule-based signals.

**Stack:** Python, Flask, FAISS, Sentence-Transformers, PyMuPDF, Tesseract, EasyOCR, httpx; vanilla HTML/CSS/JS frontend. The LLM is reached through [AIPipe](https://aipipe.org), an OpenAI-compatible proxy, so any OpenAI-compatible endpoint can be used.

---

## Run it locally

**Requirements:** Python 3.10+, about 8 GB RAM (the embedding model is ~2 GB), and optionally [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) for offline OCR.

```bash
git clone https://github.com/saumyakumarchauhan/legalai-rag.git
cd legalai-rag
pip install -r requirements.txt

cp .env.example .env        # then put your AIPipe token in .env
python app.py               # open http://localhost:7860
```

The first start downloads the embedding model, which takes a few minutes.

### The legal index (optional, for precedents)

The FAISS index (`faiss_index.bin`, ~709 MB, and `faiss_index.bin.meta.json`) is too large for this repository and is hosted with the Hugging Face Space. Without it the app still works: chat, brief and verify run on your document, but no precedents are shown. To download it into the project folder:

```bash
python -c "from huggingface_hub import hf_hub_download as d; [d('Saumyakumar/legalai-rag', f, repo_type='space', local_dir='.') for f in ('faiss_index.bin', 'faiss_index.bin.meta.json')]"
```

To build your own index instead, see `download_datasets.ipynb`, `build_embeddings.py` and `build_faiss.py`.

### Configuration

All settings go in `.env` (see `.env.example`):

| Variable | Required | Description |
|---|---|---|
| `AIPIPE_API_KEY` | yes | Your AIPipe token (or any OpenAI-compatible API key) |
| `AIPIPE_API_URL` | yes | Chat completions endpoint, e.g. `https://aipipe.org/openai/v1/chat/completions` |
| `AIPIPE_MODEL` | no | Model name, default `gpt-4.1-mini`. Must support images for vision OCR |
| `VISION_OCR` | no | Set to `0` to keep scanned pages on your machine and use only Tesseract/EasyOCR |
| `TESSERACT_CMD` | no | Path to the Tesseract binary if it is not on `PATH` (common Windows install paths are found automatically) |

### Docker

```bash
docker build -t legalai-rag .
docker run -p 7860:7860 --env-file .env legalai-rag
```

Put the index files in the project folder before building if you want precedent search inside the container.

---

## API

All endpoints accept and return JSON (upload uses `multipart/form-data`).

| Method | Endpoint | Body | Purpose |
|---|---|---|---|
| `GET` | `/api/status` | | Model and index status |
| `POST` | `/api/upload` | `file` | Extract and chunk a document; returns `file_id` (max 50 MB) |
| `POST` | `/api/analyze` | `question`, `file_id`, optional `history` | Answer a question about an uploaded document |
| `POST` | `/api/chat` | `question`, optional `history` | Answer a general legal question from the index |
| `POST` | `/api/brief` | `file_id` | Structured brief |
| `POST` | `/api/verify` | `file_id` | Completeness verification |
| `GET` | `/api/document/<file_id>` | | Uploaded document info |
| `DELETE` | `/api/clear/<file_id>` | | Remove an uploaded document |
| `GET` | `/health` | | Health check |

`history` is a list of `{"role": "user" | "assistant", "content": "..."}` messages; the last 8 are used.

```python
import requests

base = "http://localhost:7860"
with open("agreement.pdf", "rb") as f:
    file_id = requests.post(f"{base}/api/upload", files={"file": f}).json()["file_id"]

answer = requests.post(f"{base}/api/analyze", json={
    "question": "What is the notice period for termination?",
    "file_id": file_id,
}).json()
print(answer["response"])

report = requests.post(f"{base}/api/verify", json={"file_id": file_id}).json()["verification"]
print(report["score_pct"], report["assessment_text"])
```

---

## Project structure

```
app.py                    Flask server and API routes
rag.py                    Extraction, OCR, embeddings, FAISS search, LLM prompts, brief and verify logic
chunking.py               Splits documents into overlapping chunks
tests/                    Unit tests (python -m unittest discover tests)
index.html                Single-page frontend (no build step)
build_embeddings.py       Build embeddings for the legal corpus
build_faiss.py            Build the FAISS index from the embeddings
download_datasets.ipynb   Fetch the source legal datasets
Dockerfile                Container image (Hugging Face Spaces, port 7860)
.env.example              Configuration template
```

---

## Privacy

An uploaded file is deleted as soon as its text has been read; the text stays in the server's memory until the document is cleared or the server restarts. Document text, and for scanned files the page images, are sent to the configured LLM provider for analysis. Set `VISION_OCR=0` to keep scanned images local. Avoid uploading sensitive identity documents to a public deployment.

## License

MIT - see [LICENSE](LICENSE).

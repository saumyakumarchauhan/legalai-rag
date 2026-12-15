import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
import os
import re
import httpx
from typing import List, Dict, Tuple
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
AIPIPE_API_KEY = os.getenv("AIPIPE_API_KEY")
AIPIPE_API_URL = os.getenv("AIPIPE_API_URL")
AIPIPE_MODEL = os.getenv("AIPIPE_MODEL", "gpt-4.1-mini")  # override via .env if needed

# ---------------- OCR & Document Imports ----------------
import pytesseract
import docx
from PIL import Image
from langdetect import detect_langs
import easyocr
import fitz  # PyMuPDF - Better PDF handling
import shutil
import time as _time


def _configure_tesseract():
    """Point pytesseract at the Tesseract binary when it is installed but not on PATH
    (the usual case on Windows). TESSERACT_CMD in .env overrides everything."""
    override = os.getenv("TESSERACT_CMD")
    if override and os.path.exists(override):
        pytesseract.pytesseract.tesseract_cmd = override
        return
    if shutil.which("tesseract"):
        return
    for candidate in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ):
        if os.path.exists(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            return


_configure_tesseract()

# ========== CONFIG ==========
INDEX_PATH = "faiss_index.bin"
META_PATH = "faiss_index.bin.meta.json"
MODEL_NAME = "intfloat/multilingual-e5-large"
TOP_K_EXTERNAL = 3
TOP_K_DOCUMENT = 2
TOP_K_VERIFICATION = 3
DOCUMENT_PATH = "licence.pdf"
QUESTION_PATH = "question.txt"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# ============================

# ----------------------------- 
# AIPipe LLM Helper
# ----------------------------- 
def call_aipipe(messages: list, max_tokens: int = 1000, temperature: float = 0.3,
                json_mode: bool = False, timeout: float = 90.0) -> str:
    """Call AIPipe (OpenAI-compatible) API and return response text.

    json_mode asks the model for a JSON object (OpenAI response_format)."""
    if not AIPIPE_API_KEY or not AIPIPE_API_URL:
        raise ValueError(
            "AIPIPE_API_KEY and AIPIPE_API_URL must be set in environment variables / .env file"
        )

    headers = {
        "Authorization": f"Bearer {AIPIPE_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": AIPIPE_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    # Transient network failures (DNS blips, dropped connections, 429/5xx) are retried
    # with a short backoff before giving up with a readable message.
    attempts = 3
    last_error = None
    for attempt in range(attempts):
        try:
            response = httpx.post(AIPIPE_API_URL, headers=headers, json=payload, timeout=timeout)
            if response.status_code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                last_error = f"HTTP {response.status_code}"
                _time.sleep(1.5 * (attempt + 1))
                continue
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            if code in (401, 403):
                if "expired" in e.response.text.lower():
                    raise RuntimeError(
                        "The AIPipe token has expired (AIPipe tokens are valid for 7 days). "
                        "Get a new one at https://aipipe.org/login and update AIPIPE_API_KEY.")
                raise RuntimeError("AIPipe rejected the API key (HTTP %d). Check AIPIPE_API_KEY in .env." % code)
            raise RuntimeError(f"AIPipe HTTP error {code}: {e.response.text[:300]}")
        except httpx.TimeoutException as e:
            last_error = f"timed out ({e.__class__.__name__})"
        except httpx.TransportError as e:
            last_error = str(e) or e.__class__.__name__
        except Exception as e:
            raise RuntimeError(f"AIPipe call failed: {e}")
        if attempt < attempts - 1:
            _time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(
        "Could not reach the AI service (AIPipe) after %d attempts: %s. "
        "Check your internet connection and try again." % (attempts, last_error)
    )

# ----------------------------- 
# Enhanced PDF Extraction Functions
# ----------------------------- 
def extract_text_from_pdf_pymupdf(pdf_path):
    """Extract text from PDF using PyMuPDF (fitz) - more reliable than PyPDF2."""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text()
            text += page_text + "\n"
        doc.close()
        return text.strip()
    except Exception as e:
        print(f"⚠️ PyMuPDF extraction failed: {e}")
        return ""

VISION_OCR = os.getenv("VISION_OCR", "1").strip().lower() not in ("0", "false", "no", "off")

VISION_OCR_PROMPT = """Transcribe this scanned document image into plain text.
Rules:
- Copy every printed and handwritten word, number and code EXACTLY as shown, in natural reading order.
  Be especially exact with ID numbers, dates, amounts and names - never guess or "correct" them.
- Keep text in its original script (e.g. Hindi in Devanagari) and also keep the English text; do not translate.
- Put each visual element on its own line in square brackets where it appears, e.g. [Photograph], [Signature],
  [QR code], [Hologram], [Government emblem], [Seal / stamp], [Barcode], [Thumb impression].
- Write [illegible] for text you genuinely cannot read.
- Output only the transcription - no commentary, no markdown."""


def ocr_with_vision(img) -> str:
    """OCR a page image with the configured vision-capable LLM (AIPipe). Far more accurate than
    Tesseract on photographed cards, coloured backgrounds and mixed Hindi/English text.
    Returns "" when disabled (VISION_OCR=0), unconfigured or on any failure, so callers fall back."""
    if not (VISION_OCR and AIPIPE_API_KEY and AIPIPE_API_URL):
        return ""
    try:
        import base64
        from io import BytesIO
        im = img.convert("RGB") if isinstance(img, Image.Image) else Image.open(img).convert("RGB")
        im.thumbnail((2048, 2048))
        buf = BytesIO()
        im.save(buf, "JPEG", quality=90)
        data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        messages = [{"role": "user", "content": [
            {"type": "text", "text": VISION_OCR_PROMPT},
            {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
        ]}]
        out = call_aipipe(messages, max_tokens=3000, temperature=0, timeout=120.0)
        out = re.sub(r"^```[a-z]*\s*|\s*```$", "", out.strip())
        print(f"   Vision OCR extracted {len(out)} characters")
        return out
    except Exception as e:
        print(f"⚠️ Vision OCR failed, falling back to local OCR: {e}")
        return ""


def extract_text_from_pdf_with_ocr(pdf_path):
    """Extract text from PDF using OCR as fallback."""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text()
            if len(page_text.strip()) < 50:
                pix = page.get_pixmap(matrix=fitz.Matrix(3, 3))
                from io import BytesIO
                img = Image.open(BytesIO(pix.tobytes("png"))).convert("RGB")
                vision_text = ocr_with_vision(img)
                if len(vision_text.strip()) >= 20:
                    text += vision_text + "\n"
                    continue
                ocr_text = ocr_with_fallback_strategies(img)
                if len(ocr_text.strip()) < 20:
                    easy = ocr_with_easyocr(img)
                    if len(easy.strip()) > len(ocr_text.strip()):
                        ocr_text = easy
                if len(ocr_text.strip()) > len(page_text.strip()):
                    page_text = ocr_text
            text += page_text + "\n"
        doc.close()
        return text.strip()
    except Exception as e:
        print(f"⚠️ PDF OCR extraction failed: {e}")
        return ""


def detect_languages(text_chunk):
    """Detect probable languages in a text chunk."""
    try:
        langs = detect_langs(text_chunk)
        langs_sorted = sorted(langs, key=lambda x: x.prob, reverse=True)
        tess_langs = []
        for l in langs_sorted:
            code = l.lang
            if code == "en":
                tess_langs.append("eng")
            elif code in ["hi", "ta", "te", "bn", "mr", "gu", "kn", "ml", "pa"]:
                mapping = {"hi": "hin", "ta": "tam", "te": "tel", "bn": "ben",
                           "mr": "mar", "gu": "guj", "kn": "kan", "ml": "mal", "pa": "pan"}
                tess_langs.append(mapping[code])
        tess_langs = list(set(tess_langs))
        return "+".join(tess_langs) if tess_langs else "eng"
    except:
        return "eng"

def ocr_with_fallback_strategies(img: Image.Image):
    """Generic OCR with multiple fallback strategies."""
    strategies = [
        {"lang": "eng", "config": "--psm 6 -c preserve_interword_spaces=1"},
        {"lang": "eng", "config": "--psm 4"},
        {"lang": "eng", "config": "--psm 3"},
        {"lang": "eng+hin", "config": "--psm 6"},
        {"lang": "eng+ben", "config": "--psm 6"},
    ]
    best_text = ""
    best_score = 0
    for strategy in strategies:
        try:
            text = pytesseract.image_to_string(img, lang=strategy["lang"], config=strategy["config"])
            score = score_text_quality_generic(text)
            if score > best_score:
                best_text = text
                best_score = score
            if score > 0.7:
                break
        except Exception:
            continue
    return best_text.strip()

def score_text_quality_generic(text):
    """Generic text quality scoring."""
    if not text or len(text.strip()) < 20:
        return 0
    lines = text.split('\n')
    words = text.split()
    valid_words = [word for word in words if 2 <= len(word) <= 25]
    word_ratio = len(valid_words) / len(words) if words else 0
    valid_lines = [line for line in lines if 5 <= len(line.strip()) <= 120]
    line_ratio = len(valid_lines) / len(lines) if lines else 0
    common_elements = sum([
        bool(re.search(r'\d', text)),
        bool(re.search(r'[A-Za-z]{3,}', text)),
        bool(re.search(r'[.!?]', text)),
        len(set(words)) > 5,
    ])
    score = (word_ratio * 0.3) + (line_ratio * 0.3) + (common_elements * 0.1)
    return min(score, 1.0)

_EASYOCR_READER = None


def ocr_with_easyocr(img_path):
    """Alternative OCR using EasyOCR. Accepts a file path or a PIL image."""
    global _EASYOCR_READER
    try:
        if _EASYOCR_READER is None:
            _EASYOCR_READER = easyocr.Reader(['en'], gpu=torch.cuda.is_available(), verbose=False)
        source = img_path
        if isinstance(img_path, Image.Image):
            source = np.array(img_path.convert("RGB"))
        result = _EASYOCR_READER.readtext(source, paragraph=True)
        text = " ".join([item[1] for item in result])
        return text
    except Exception as e:
        print(f"⚠️ EasyOCR failed: {e}")
        return ""

def load_document(path):
    """Load and extract text from various document formats."""
    return load_document_with_info(path)[0]


def load_document_with_info(path):
    """Like load_document, but also reports how the text was obtained:
    returns (text, {"method": "text" | "ocr"})."""
    ext = os.path.splitext(path)[1].lower()
    text = ""
    method = "text"

    if ext == ".txt":
        print("📝 Text file detected → Reading directly...")
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

    elif ext == ".pdf":
        print("📄 PDF detected → Using enhanced extraction methods...")
        text = extract_text_from_pdf_pymupdf(path)
        print(f"   PyMuPDF extracted {len(text)} characters")

        if len(text.strip()) < 100:
            print("   Trying PyPDF2 as backup...")
            try:
                from PyPDF2 import PdfReader
                reader = PdfReader(path)
                pypdf2_text = ""
                for page in reader.pages:
                    pypdf2_text += (page.extract_text() or "") + "\n"
                if len(pypdf2_text) > len(text):
                    text = pypdf2_text
                    print(f"   Used PyPDF2, extracted {len(text)} characters")
            except Exception as e:
                print(f"⚠️ PyPDF2 extraction failed: {e}")

        if len(text.strip()) < 100:
            print("   Trying pdfminer as backup...")
            try:
                from pdfminer.high_level import extract_text as pdfminer_extract_text
                pdfminer_text = pdfminer_extract_text(path)
                if pdfminer_text and len(pdfminer_text) > len(text):
                    text = pdfminer_text
                    print(f"   Used pdfminer, extracted {len(text)} characters")
            except ImportError:
                print("💡 Install pdfminer.six: pip install pdfminer.six")
            except Exception as e:
                print(f"⚠️ pdfminer failed: {e}")

        if len(text.strip()) < 100:
            print("   Trying OCR extraction as final fallback...")
            ocr_text = extract_text_from_pdf_with_ocr(path)
            if ocr_text and len(ocr_text) > len(text):
                text = ocr_text
                method = "ocr"
                print(f"   Used OCR, extracted {len(text)} characters")

    elif ext in [".doc", ".docx"]:
        print("📝 Word document detected → Extracting text...")
        doc = docx.Document(path)
        for para in doc.paragraphs:
            text += para.text + "\n"

    elif ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]:
        print("🖼️  Image detected → Using OCR...")
        method = "ocr"
        img = Image.open(path)
        text = ocr_with_vision(img)
        if len(text.strip()) < 20:
            text = ocr_with_fallback_strategies(img)
        if len(text.strip()) < 50:
            print("   Trying EasyOCR as fallback...")
            easyocr_text = ocr_with_easyocr(path)
            if len(easyocr_text) > len(text):
                text = easyocr_text

    else:
        raise ValueError(f"Unsupported file format: {ext}")

    text = re.sub(r'\s+', ' ', text).strip()
    return text, {"method": method}

# -----------------------------
# Text Chunking Functions
# -----------------------------
def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[str]:
    if not text.strip():
        return [""]

    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current = [], []
    total_len = 0

    for sentence in sentences:
        if total_len + len(sentence) > chunk_size and current:
            chunks.append(" ".join(current).strip())
            current = current[-overlap // 10:]
            total_len = sum(len(s) for s in current)
        current.append(sentence)
        total_len += len(sentence)

    if current:
        chunks.append(" ".join(current).strip())

    return chunks if chunks else [""]

# ----------------------------- 
# FAISS + Embedding Functions
# ----------------------------- 
def load_index():
    print(f"📖 Loading FAISS index from {INDEX_PATH}...")
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if index.ntotal != len(meta["ids"]):
        print("⚠️ WARNING: Index and metadata size mismatch!")
    print(f"✅ Loaded index with {index.ntotal} entries, dim {index.d}")
    return index, meta

def embed_texts(texts, model, batch_size=32):
    """Generate embeddings for texts in batches."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        emb = model.encode(
            batch,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        all_embeddings.append(emb)
    return np.vstack(all_embeddings).astype("float32")

def search_external_index(index, meta, model, query, k=TOP_K_EXTERNAL):
    """Search the external FAISS index."""
    q_emb = embed_texts([query], model)
    scores, indices = index.search(q_emb, k)

    results = []
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
        if idx >= 0 and idx < len(meta["ids"]):
            results.append({
                "id": meta["ids"][idx],
                "score": float(score),
                "text": meta["texts"][idx],
                "source": "external"
            })
    return results

def search_document_chunks(chunks: List[str], model, query: str, k=TOP_K_DOCUMENT):
    """Find most relevant chunks from the uploaded document."""
    if not chunks or not any(chunk.strip() for chunk in chunks):
        return []

    valid_chunks = [chunk for chunk in chunks if chunk.strip()]
    if not valid_chunks:
        return []

    chunk_embeddings = embed_texts(valid_chunks, model)
    query_embedding = embed_texts([query], model)
    similarities = np.dot(chunk_embeddings, query_embedding.T).flatten()
    top_indices = np.argsort(similarities)[::-1][:k]

    results = []
    for idx in top_indices:
        results.append({
            "id": f"doc_chunk_{idx}",
            "score": float(similarities[idx]),
            "text": valid_chunks[idx],
            "source": "document"
        })
    return results

# ----------------------------- 
# Legal Document Verification Functions
# ----------------------------- 
_MONTHS = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
            r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_ROLE_WORDS = (r"landlord|tenant|lessor|lessee|licensor|licensee|employer|employee|buyer|seller|vendor|"
               r"purchaser|borrower|lender|guarantor|petitioner|respondent|plaintiff|defendant|appellant|"
               r"applicant|complainant|accused|assignor|assignee|mortgagor|mortgagee|donor|donee|testator|"
               r"executor|executant|deponent|principal|attorney|first party|second party|disclosing party|"
               r"receiving party|service provider|contractor|consultant|franchisor|franchisee|"
               r"party of the first part|party of the second part")

# Each rule: list of regexes; the first match is returned as evidence.
RULE_PATTERNS = {
    "parties": [
        r"\b(?:by\s+and\s+)?between\b.{3,200}?\band\b",
        rf"\b(?:{_ROLE_WORDS})\b",
    ],
    "dates": [
        rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?{_MONTHS}\.?,?\s+\d{{4}}\b",
        rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b",
        r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b",
        r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b",
    ],
    "signatures": [
        r"in\s+witness\s+where(?:of|as)",
        r"\bsigned\s+(?:by|and\s+delivered|on\s+behalf)\b",
        r"\bsignature\s+of\b",
        r"\bauthori[sz]ed\s+signatory\b",
        r"\bsd/-",
        r"\bexecuted\s+(?:by|on|at|this)\b",
        r"\bsignature\b",
    ],
    "jurisdiction": [
        r"\bsubject\s+to\s+(?:the\s+)?(?:exclusive\s+)?jurisdiction\b",
        r"\bgoverned\s+by\s+(?:and\s+construed\s+in\s+accordance\s+with\s+)?the\s+laws?\b",
        r"\bgoverning\s+law\b",
        r"\bjurisdiction\b",
        r"\bcourts?\s+(?:at|of|in)\s+[A-Z][a-z]+",
        r"\b(?:high|supreme|district|civil|family|consumer)\s+court\b",
        r"\barbitration\b",
        r"\btribunal\b",
    ],
    "witnesses": [r"\bwitness(?:es)?\s*(?:[:1-9]|\(1\))", r"\bin\s+the\s+presence\s+of\b", r"\bwitnesses\b"],
    "consideration": [r"(?:rs\.?|inr|₹)\s*[\d,]+", r"\bconsideration\b", r"\b(?:rent|fee|fees|salary|price|remuneration)\b"],
    "stamp_registration": [r"\be-?stamp", r"\bstamp\s+(?:duty|paper)\b", r"\bsub-?registrar\b", r"\bnotar(?:y|ised|ized)\b",
                           r"\bregistered\s+(?:under|at|with)\b"],
}
RULE_LABELS = {
    "parties": "Identified parties",
    "dates": "Date of execution",
    "signatures": "Signatures / execution",
    "jurisdiction": "Governing law / jurisdiction",
    "witnesses": "Witnesses / attestation",
    "consideration": "Consideration / financial terms",
    "stamp_registration": "Stamp duty / registration / notarisation",
}
RULE_IMPORTANCE = {
    "parties": "critical", "dates": "critical", "signatures": "critical", "jurisdiction": "important",
    "witnesses": "recommended", "consideration": "important", "stamp_registration": "recommended",
}

LEGAL_TERMS = [
    "hereby", "hereinafter", "whereas", "herein", "thereof", "thereto", "pursuant", "notwithstanding",
    "shall", "agreement", "the parties", "clause", "indemnif", "liabilit", "terminat", "jurisdiction",
    "court", "deed", "witness", "executed", "covenant", "breach", "arbitration", "governing law",
    "consideration", "lessee", "lessor", "tenant", "landlord", "petition", "affidavit", "notary",
    "stamp", "annexure", "schedule", "act, 1", "section ", "hon'ble", "plaintiff", "defendant",
    "respondent", "deponent", "licensee", "licensor", "attorney", "solemnly",
]


def rule_signals(text: str) -> dict:
    """Deterministic signals: which formal elements appear, with the matching text as evidence,
    plus a crude 'legal language density' score (legal terms per 1,000 words)."""
    text = text or ""
    found = {}
    for key, patterns in RULE_PATTERNS.items():
        hit = None
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE | re.DOTALL)
            if m:
                s, e = max(0, m.start() - 50), min(len(text), m.end() + 50)
                hit = re.sub(r"\s+", " ", text[s:e]).strip()
                break
        found[key] = hit
    # 'parties' via a bare role word is weak evidence: require two distinct roles or a between..and clause.
    if found["parties"] and not re.search(RULE_PATTERNS["parties"][0], text, re.IGNORECASE | re.DOTALL):
        roles = {r.lower() for r in re.findall(rf"\b(?:{_ROLE_WORDS})\b", text, re.IGNORECASE)}
        if len(roles) < 2:
            found["parties"] = None
    low = text.lower()
    words = max(1, len(re.findall(r"\w+", low)))
    hits = sum(low.count(t) for t in LEGAL_TERMS)
    return {"found": found, "legal_density": round(hits * 1000 / words, 1), "word_count": words}


def run_document_verifier_rules(text: str):
    """Rule-based checker for legal document validation (core four checks)."""
    found = rule_signals(text)["found"]
    checks = {k: bool(found[k]) for k in ("signatures", "dates", "parties", "jurisdiction")}
    score = sum(checks.values())
    return checks, score

def run_document_verifier(document_text: str, index, meta, model, top_k=TOP_K_VERIFICATION):
    """Main document verifier."""
    rules, sufficiency_score = run_document_verifier_rules(document_text)
    chunks = chunk_text(document_text)
    chunk_results = []

    if document_text.strip():
        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue
            try:
                chunk_emb = embed_texts([chunk], model)
                D, I = index.search(chunk_emb, top_k)
                similar_cases = []
                for idx, score in zip(I[0], D[0]):
                    if 0 <= idx < len(meta["ids"]):
                        similar_cases.append({
                            "id": meta["ids"][idx],
                            "summary": meta["texts"][idx][:300] + "...",
                            "similarity_score": float(score)
                        })
            except Exception:
                similar_cases = []

            chunk_results.append({
                "chunk_index": i,
                "chunk_preview": chunk[:100] + "..." if len(chunk) > 100 else chunk,
                "similar_cases": similar_cases
            })

    return {
        "sufficiency_score": sufficiency_score,
        "rule_checklist": rules,
        "chunks": chunk_results
    }

def print_verification_results(verification_results, document_text):
    """Display verification results."""
    print("\n" + "=" * 80)
    print("📋 LEGAL DOCUMENT VERIFICATION REPORT")
    print("=" * 80)

    if document_text.strip():
        preview = document_text[:200] + "..." if len(document_text) > 200 else document_text
        print(f"\n📄 Document Preview: {preview}")
    else:
        print(f"\n📄 Document Preview: [EMPTY DOCUMENT - NO TEXT EXTRACTED]")
    print(f"📊 Document Length: {len(document_text)} characters")

    total_checks = len(verification_results['rule_checklist'])
    print(f"\n✅ Legal Document Sufficiency Score: {verification_results['sufficiency_score']}/{total_checks}")

    for check, passed in verification_results['rule_checklist'].items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"   - {check.replace('_', ' ').title()}: {status}")

    core_score = verification_results['sufficiency_score']
    if core_score == 4:
        print("\n📋 Overall Assessment: ✅ Document appears to be a complete legal document")
    elif core_score >= 3:
        print("\n📋 Overall Assessment: ⚠️ Document appears mostly complete but may be missing key elements")
    elif core_score >= 2:
        print("\n📋 Overall Assessment: ⚠️ Document may be incomplete or informal")
    else:
        print("\n📋 Overall Assessment: ❌ Document appears incomplete or not a formal legal document")

    meaningful_chunks = [chunk for chunk in verification_results['chunks']
                         if chunk['similar_cases'] and len(chunk['chunk_preview'].strip()) > 10]
    if meaningful_chunks:
        print(f"\n🔍 Legal Precedent Analysis ({len(meaningful_chunks)} meaningful chunks):")
        for chunk in meaningful_chunks:
            if chunk['similar_cases']:
                print(f"\n   Chunk: '{chunk['chunk_preview']}'")
                print(f"     Top match: {chunk['similar_cases'][0]['id']} (score: {chunk['similar_cases'][0]['similarity_score']:.4f})")

    print("=" * 80)

# ----------------------------- 
# Document Briefing Functions
# ----------------------------- 
def clean_empty(d):
    """Remove empty values from nested dictionary/list structure."""
    if isinstance(d, dict):
        return {k: clean_empty(v) for k, v in d.items() if v not in [None, [], {}, ""]}
    elif isinstance(d, list):
        return [clean_empty(v) for v in d if v not in [None, [], {}, ""]]
    else:
        return d

def extract_json(text):
    """Extract the first JSON object from a model response (tolerates code fences and chatter)."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?\s*|\s*```", "", text, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text[start:])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        start = text.find("{", start + 1)
    return None


# -----------------------------
# Shared helpers for the LLM analysis layer
# -----------------------------
MAX_LLM_DOC_CHARS = 60000      # gpt-4.1-mini has a large context; send whole documents where possible
FULL_DOC_ANSWER_CHARS = 24000  # below this, Q&A sees the entire document instead of retrieved chunks

DOC_CATEGORIES = [
    "contract", "lease", "employment", "nda", "power_of_attorney", "deed", "will", "affidavit",
    "court_order", "judgment", "pleading", "legal_notice", "licence_permit", "certificate",
    "identity_document", "corporate", "policy_terms", "other_legal", "non_legal",
]
# Documents issued by an authority (not drafted between parties): judged on their standard
# fields and on the quality of the copy, never on contract clauses.
ISSUED_CATEGORIES = {"identity_document", "certificate", "licence_permit"}
_PLACEHOLDERS = {
    "", "n/a", "na", "none", "null", "unknown", "not specified", "not mentioned", "not available",
    "not provided", "not stated", "not applicable", "nil", "-", "--", "—", "unspecified", "not found",
}


def build_document_context(text: str, max_chars: int = MAX_LLM_DOC_CHARS):
    """Return (context, truncated). Long documents keep the head and the tail, where
    parties, recitals, signatures and attestation usually sit."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text, False
    head = int(max_chars * 0.7)
    tail = max_chars - head
    return (text[:head] + "\n\n[... middle portion omitted for length ...]\n\n" + text[-tail:]), True


def call_aipipe_json(messages: list, max_tokens: int = 2500, temperature: float = 0.1) -> dict:
    """Call the LLM expecting a JSON object. Uses JSON mode, falls back to plain mode,
    and makes one repair attempt if the output does not parse."""
    try:
        raw = call_aipipe(messages, max_tokens=max_tokens, temperature=temperature, json_mode=True)
    except RuntimeError as e:
        if "HTTP error 4" not in str(e):  # only retry without JSON mode on client errors
            raise
        raw = call_aipipe(messages, max_tokens=max_tokens, temperature=temperature)
    obj = extract_json(raw)
    if obj is not None:
        return obj
    repair = messages + [
        {"role": "assistant", "content": raw[:6000]},
        {"role": "user", "content": "That was not valid JSON. Return the same content as ONE valid JSON object only."},
    ]
    obj = extract_json(call_aipipe(repair, max_tokens=max_tokens, temperature=0, json_mode=True))
    if obj is None:
        raise RuntimeError("The model did not return valid JSON")
    return obj


def _s(v, limit=600):
    """Clean scalar -> string, or None for empty/placeholder values."""
    if v is None or isinstance(v, (dict, list)):
        return None
    s = re.sub(r"\s+", " ", str(v)).strip()
    if s.lower().rstrip(".") in _PLACEHOLDERS:
        return None
    return s[:limit]


def _list(v, limit=20):
    if v is None:
        return []
    if not isinstance(v, list):
        v = [v]
    return v[:limit]


def _str_list(v, limit=20, size=500):
    return [x for x in (_s(i, size) for i in _list(v, limit)) if x]


def _obj_list(v, fields, limit=20, size=600, required=None):
    """List of dicts restricted to `fields`; plain strings go into the first field."""
    out = []
    for item in _list(v, limit):
        if isinstance(item, dict):
            row = {f: _s(item.get(f), size) for f in fields}
        else:
            row = {f: None for f in fields}
            row[fields[0]] = _s(item, size)
        row = {k: val for k, val in row.items() if val}
        if row and (required is None or row.get(required)):
            out.append(row)
    return out


def _enum(v, allowed, default):
    v = str(v or "").strip().lower().replace(" ", "_").replace("-", "_")
    return v if v in allowed else default


def _profile(raw: dict) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    category = _enum(raw.get("category"), DOC_CATEGORIES, "other_legal")
    is_legal = raw.get("is_legal_document")
    if not isinstance(is_legal, bool):
        is_legal = category != "non_legal"
    if not is_legal:
        category = "non_legal"
    try:
        conf = max(0.0, min(1.0, float(raw.get("confidence"))))
    except (TypeError, ValueError):
        conf = None
    out = {
        "is_legal_document": is_legal,
        "document_type": _s(raw.get("document_type"), 120) or ("Legal document" if is_legal else "Non-legal document"),
        "category": category,
        "jurisdiction": _s(raw.get("jurisdiction"), 120),
        "language": _s(raw.get("language"), 40),
        "reason": _s(raw.get("reason"), 400),
    }
    if conf is not None:
        out["confidence"] = round(conf, 2)
    return {k: v for k, v in out.items() if v is not None}


PROFILE_SPEC = """"document_profile": {
    "is_legal_document": true | false,
    "document_type": "specific type, e.g. 'Residential Leave and Licence Agreement', 'Non-Disclosure Agreement', 'Judgment of the High Court', 'PAN Card', 'Aadhaar Letter', 'Resume / CV'",
    "category": one of """ + json.dumps(DOC_CATEGORIES) + """,
    "jurisdiction": "jurisdiction the document indicates, or null",
    "language": "primary language of the document",
    "confidence": 0.0-1.0,
    "reason": "one sentence on why it is / is not a legal instrument"
  }"""


# -----------------------------
# Document Briefing
# -----------------------------
BRIEF_SYSTEM = """You are a senior legal analyst preparing a case-file brief for a practising lawyer.
You output one strict JSON object and nothing else.
Extract only what the document actually states. Never guess, never infer recipients or purposes that are not written,
and never fill gaps with placeholders such as "Not specified" - leave the field out or use an empty list instead.
Quote figures, dates, names and clause numbers exactly as written."""

BRIEF_SCHEMA = """{
  """ + PROFILE_SPEC + """,
  "metadata": {
    "title": "title or heading of the document",
    "date": "execution / issue date exactly as written",
    "place": "place of execution or issue",
    "issuer": "authority or person that issued / authored it, only if stated",
    "reference_numbers": ["case, file, registration or reference numbers"],
    "governing_law": "governing law / jurisdiction clause, if any"
  },
  "parties": [{"name": "...", "role": "e.g. Landlord / Licensor, Petitioner", "details": "address, ID or representative if stated"}],
  "summary": "3-4 sentences in plain English: what the document is, whom it binds, and its core legal effect",
  "key_sections": [{"section": "clause number and heading, e.g. 'Clause 4 - Security Deposit'", "content": "precise 1-2 sentence summary with the actual figures"}],
  "obligations": [{"party": "who must act", "obligation": "what they must do or must not do"}],
  "financial_terms": [{"item": "e.g. Monthly rent, Security deposit, Penalty", "value": "amount and terms exactly as written"}],
  "important_dates": [{"date": "as written", "event": "what happens on / by that date"}],
  "legal_implications": ["rights, remedies, liabilities and consequences that flow from the document"],
  "risk_flags": [{"severity": "high | medium | low", "issue": "short title", "detail": "why it matters for the client"}],
  "missing_or_unclear": ["important points the document omits or leaves ambiguous"]
}"""


def _normalize_brief(raw: dict) -> dict:
    profile = _profile(raw.get("document_profile"))
    meta_raw = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    metadata = {
        "document_type": profile.get("document_type"),
        "title": _s(meta_raw.get("title"), 200),
        "date": _s(meta_raw.get("date"), 120),
        "place": _s(meta_raw.get("place"), 120),
        "issuer": _s(meta_raw.get("issuer"), 200),
        "reference_numbers": _str_list(meta_raw.get("reference_numbers"), 10, 120),
        "governing_law": _s(meta_raw.get("governing_law"), 200),
        "jurisdiction": profile.get("jurisdiction"),
    }
    risks = _obj_list(raw.get("risk_flags"), ["issue", "detail", "severity"], 10, required="issue")
    for r in risks:
        r["severity"] = _enum(r.get("severity"), ["high", "medium", "low"], "medium")
    brief = {
        "document_profile": profile,
        "metadata": {k: v for k, v in metadata.items() if v},
        "parties": _obj_list(raw.get("parties"), ["name", "role", "details"], 12, 300, required="name"),
        "summary": _s(raw.get("summary"), 1500),
        "key_sections": _obj_list(raw.get("key_sections"), ["section", "content"], 14, 700, required="content"),
        "obligations": _obj_list(raw.get("obligations"), ["obligation", "party"], 20, 500, required="obligation"),
        "financial_terms": _obj_list(raw.get("financial_terms"), ["item", "value"], 15, 300, required="value"),
        "important_dates": _obj_list(raw.get("important_dates"), ["date", "event"], 15, 300, required="date"),
        "legal_implications": _str_list(raw.get("legal_implications"), 10, 600),
        "risk_flags": risks,
        "missing_or_unclear": _str_list(raw.get("missing_or_unclear"), 10, 400),
    }
    return {k: v for k, v in brief.items() if v}


def run_brief_mode(query: str, document_text: str, filename: str = None):
    """Generate a structured, type-aware document brief using AIPipe."""
    if not document_text or not document_text.strip():
        return None

    context, truncated = build_document_context(document_text)
    note = " (long document: the middle portion is omitted)" if truncated else ""
    prompt = f"""Prepare a structured brief of the document below.

Return JSON with exactly this shape (omit keys or use [] when nothing applies):
{BRIEF_SCHEMA}

Guidance:
- key_sections: up to 10 entries, in document order, covering every substantive clause or part.
- obligations: one entry per distinct duty, attributed to the right party.
- If the document is NOT a legal instrument (e.g. a resume, article or report), set is_legal_document to false,
  brief it accurately for what it is, and leave obligations, legal_implications and risk_flags empty
  unless they genuinely exist.
- Task from the user: {query}

DOCUMENT{f' "{filename}"' if filename else ''} - {len(document_text):,} characters{note}:
<<<
{context}
>>>"""

    messages = [
        {"role": "system", "content": BRIEF_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    return _normalize_brief(call_aipipe_json(messages, max_tokens=3000, temperature=0.1))

# ----------------------------- 
# Main LLM Answer Functions (replacing Gemini)
# ----------------------------- 
ANSWER_SYSTEM = """You are LegalAI, a senior legal research assistant. You write like an experienced advocate briefing a client:
precise, well-organised and plain-spoken.

How to answer:
1. Open with the direct answer in one to three sentences. No preamble ("Based on the provided documents...", "Certainly!", "Great question").
2. Then give the supporting analysis. Use short '###' headings and bullet points only where they genuinely help; keep simple answers short.
   Use **bold** sparingly for the decisive facts (amounts, deadlines, parties).
3. Ground every statement about the uploaded document in its text and cite it inline as [Doc] (whole document) or [D1], [D2] (excerpts).
   Quote figures, dates, names and clause numbers exactly.
4. Knowledge-base precedents [P1], [P2]... are retrieved automatically and are often only loosely related. Rely on and cite one
   only if it is genuinely on point. Otherwise ignore it silently - never comment on the relevance of the retrieved material.
5. You may use well-established general legal knowledge. Name a statute, section, article or case only when you are certain the
   citation is correct; otherwise state the principle without a number. Never invent authorities, facts or clauses.
6. If the information needed is not available, say so plainly and state what is needed to answer.
7. If the question is casual or the document is not a legal instrument, simply answer what was asked, accurately and concisely.
   Do not lecture about the absence of legal content.
8. Only when your answer tells the user what their legal rights, liabilities or options are in their own situation, end with
   this italic line: *This is general information, not legal advice; consult an advocate for your specific facts.*
   Never add it to answers that merely describe or summarise a document.
9. Reply in the language of the user's question."""


def ask_gemini_enhanced(query: str, external_results: List[Dict], document_results: List[Dict],
                        full_document: str = None, history: List[Dict] = None, filename: str = None):
    """Answer a question with context from the uploaded document and the precedent index.

    full_document: when the whole document is small enough, it is passed instead of excerpts.
    history: earlier turns [{"role": "user"|"assistant", "content": str}] for follow-up questions.
    Note: Function name kept as ask_gemini_enhanced for backward compatibility with app.py imports.
    """
    parts = []
    if full_document and full_document.strip():
        label = f' "{filename}"' if filename else ""
        parts.append(f"UPLOADED DOCUMENT{label} - full text, cite as [Doc]:\n<<<\n{full_document.strip()}\n>>>")
    elif document_results:
        lines = [f"UPLOADED DOCUMENT{(' ' + repr(filename)) if filename else ''} - most relevant excerpts:"]
        for i, r in enumerate(document_results, 1):
            lines.append(f"[D{i}] {r['text'].strip()[:1500]}")
        parts.append("\n\n".join(lines))
    if external_results:
        lines = ["KNOWLEDGE-BASE PRECEDENTS (auto-retrieved; use only if on point):"]
        for i, r in enumerate(external_results, 1):
            lines.append(f"[P{i}] (source: {r.get('id', 'unknown')}) {r['text'].strip()[:1200]}")
        parts.append("\n\n".join(lines))

    if not parts and not history:
        return ("I could not find any material to answer from: the document appears to be empty and no "
                "relevant precedents were retrieved. Please check that the file contains selectable text.")

    messages = [{"role": "system", "content": ANSWER_SYSTEM}]
    for turn in (history or [])[-8:]:
        role = turn.get("role")
        content = str(turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:2000]})
    context = "\n\n".join(parts) if parts else "(no additional context)"
    messages.append({"role": "user", "content": f"CONTEXT\n{context}\n\nQUESTION\n{query}"})

    return call_aipipe(messages, max_tokens=1600, temperature=0.2)

def ask_gemini_simple(document_text: str, mode="summary"):
    """Simple LLM call for document summary.
    
    Note: Function name kept as ask_gemini_simple for backward compatibility.
    """
    if not document_text.strip():
        return "❌ Cannot provide summary - the document appears to be empty or text extraction failed."

    if mode == "summary":
        user_prompt = f"""You are a legal research assistant. The user has provided the following document:

{document_text[:3000]}...

Summarize this document in 3-4 simple sentences for a non-legal audience.
Clearly state the main outcome, effective dates, and authority."""

    messages = [
        {"role": "system", "content": "You are a helpful legal research assistant."},
        {"role": "user", "content": user_prompt}
    ]

    return call_aipipe(messages, max_tokens=500, temperature=0.3)

# -----------------------------
# Full Document Verification (AI review + rule cross-check + precedents)
# -----------------------------
VERIFY_SYSTEM = """You are a meticulous legal document reviewer with expertise in Indian and common-law practice.
You audit documents for formal completeness, execution formalities and enforceability risks.
You output one strict JSON object and nothing else. Every finding must be grounded in the document text."""

VERIFY_SCHEMA = """{
  """ + PROFILE_SPEC + """,
  "checklist": [
    {"element": "short name of the required element",
     "importance": "critical | important | recommended",
     "status": "present | partial | missing | unverifiable | not_applicable",
     "evidence": "verbatim quote (max 25 words) copied exactly from the document; empty string if missing",
     "note": "one sentence explaining the finding"}
  ],
  "issues": [
    {"severity": "high | medium | low", "title": "short title", "detail": "what is wrong and why it matters",
     "recommendation": "concrete fix"}
  ],
  "summary": "2-3 sentence overall verdict written for a lawyer"
}"""

STATUS_WEIGHT = {"present": 1.0, "partial": 0.5, "missing": 0.0}
IMPORTANCE_WEIGHT = {"critical": 3, "important": 2, "recommended": 1}


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9₹]+", " ", str(s).lower()).strip()


def _evidence_in_document(evidence: str, norm_doc: str, doc_tokens: set) -> bool:
    """True if the quoted evidence really occurs in the document (exact, or near-verbatim)."""
    ev = _norm_text(evidence)
    if not ev:
        return False
    if ev in norm_doc:
        return True
    toks = ev.split()
    if len(toks) < 4:
        return False
    return sum(t in doc_tokens for t in toks) / len(toks) >= 0.85


_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def _verhoeff_ok(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


_PAN_HOLDER = {"P": "individual", "C": "company", "H": "HUF", "F": "firm", "A": "association of persons",
               "T": "trust", "B": "body of individuals", "L": "local authority", "J": "artificial juridical person",
               "G": "government"}


def id_signals(text: str) -> list:
    """Deterministic checks on Indian identifiers found in the text (PAN, Aadhaar).
    Returns checklist-style findings; these are facts, not model opinions."""
    out = []
    upper = (text or "").upper()
    pans = list(dict.fromkeys(re.findall(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", upper)))
    for pan in pans[:2]:
        kind = _PAN_HOLDER.get(pan[3])
        out.append({
            "element": "PAN number format", "kind": "pan", "value": pan, "evidence": pan,
            "status": "present" if kind else "partial",
            "note": (f"{pan} matches the PAN structure (5 letters, 4 digits, 1 letter); 4th character "
                     f"'{pan[3]}' denotes a {kind} holder." if kind else
                     f"{pan} has the PAN shape, but '{pan[3]}' is not a valid holder-type code - check for a misprint or OCR error."),
        })
    seen = set()
    # Only treat 12-digit numbers as Aadhaar when the document talks about Aadhaar at all,
    # so account numbers in contracts are not flagged as failed Aadhaar checks.
    mentions_aadhaar = re.search(r"aadhaa?r|uidai|unique identification|आधार", text or "", re.I)
    for m in ([] if not mentions_aadhaar else re.finditer(r"(?<!\d)(?<!\d )(?<!\d-)([2-9]\d{3})[ -]?(\d{4})[ -]?(\d{4})(?![ -]?\d)", text or "")):
        num = "".join(m.groups())
        if num in seen:
            continue
        seen.add(num)
        ok = _verhoeff_ok(num)
        out.append({
            "element": "Aadhaar number checksum", "kind": "aadhaar", "value": num, "evidence": m.group(0),
            "status": "present" if ok else "partial",
            "note": ("The 12-digit number passes the Aadhaar Verhoeff checksum." if ok else
                     "This 12-digit number fails the Aadhaar Verhoeff checksum - it is mistyped, misread, or not an Aadhaar number."),
        })
        if len(seen) >= 2:
            break
    if re.search(r"\b(?:X{4}|\*{4})[ -]?(?:X{4}|\*{4})[ -]?\d{4}\b", upper):
        out.append({"element": "Aadhaar number (masked)", "kind": "aadhaar", "value": None,
                    "evidence": re.search(r"\b(?:X{4}|\*{4})[ -]?(?:X{4}|\*{4})[ -]?\d{4}\b", upper).group(0),
                    "status": "present", "note": "Masked Aadhaar - only the last 4 digits are shown, as UIDAI recommends for sharing."})
    return out


def _llm_verify(document_text: str, filename: str = None, source_method: str = None, facts: list = None) -> dict:
    context, truncated = build_document_context(document_text)
    note = " (long document: the middle portion is omitted)" if truncated else ""
    ocr_note = ""
    if source_method == "ocr":
        ocr_note = """
IMPORTANT - this text was transcribed by OCR from a scanned image or photo. Visual features (photograph, signature,
hologram, seal, emblem, QR code, watermark) appear only as bracketed markers such as [Photograph] or [QR code], written by the
OCR when it saw that feature in the image: a marker means the feature IS present (status "present", quote the marker as evidence).
If a visual feature has no marker, mark it "unverifiable" (not "missing") - absence from OCR text is not evidence of absence.
Small OCR glitches are not defects of the document itself."""
    facts_note = ""
    if facts:
        facts_note = "\nVerified by deterministic checks (treat as fact):\n" + "\n".join(
            f"- {f['element']}: {f['note']}" for f in facts)
    prompt = f"""Audit the document below.

Step 1 - Classify it: is it a legal instrument or legal record (contract, lease, deed, will, power of attorney, affidavit,
court order or judgment, pleading, legal notice, licence/permit, statutory certificate, corporate resolution, terms/policy...),
an officially issued identity document (PAN card, Aadhaar, passport, voter ID, driving licence - category "identity_document",
is_legal_document true), or a non-legal document (resume, article, report, invoice, academic material...)?

Step 2a - If it is an ISSUED document (identity_document, certificate, licence_permit): it was issued by an authority, not drafted
by the holder, so NEVER test it for contract formalities (governing law clause, consideration, stamp duty, witnesses, execution
by parties) and never recommend "adding" clauses or features to it. Instead build a checklist of the 6-12 fields and features
that a genuine document of THIS type carries (e.g. PAN card: issuing authority, PAN, holder's name, father's name, date of birth,
photograph, signature, QR code; Aadhaar: UIDAI/Government of India, Aadhaar number, name, DOB or year of birth, gender, address
where it is a letter, photograph, QR code), plus consistency checks (e.g. DOB plausible, name consistent across sides).
Its issues must concern THIS COPY: legibility, missing side or page, inconsistencies, values that fail format checks, and the
practical caution for sharing sensitive identity data. Recommendations must be things the holder can actually do
(rescan, provide the other side, verify online with the issuing authority, mask the number before sharing).

Step 2b - Otherwise, build a checklist of the 8-14 elements that a complete, properly executed document of THIS specific type requires:
execution formalities and the substantive clauses expected for that type. Tailor it to the jurisdiction the document indicates.
If it indicates India (Rs./INR/₹, Indian places or statutes), include India-specific requirements where they apply
(e.g. adequate stamp duty / e-stamp for every lease and agreement; registration under s.17 of the Registration Act, 1908
only for leases from year to year or for a term exceeding one year - state rules can be stricter, e.g. Maharashtra requires
every leave-and-licence agreement to be registered; attestation by witnesses where the instrument requires it;
notarisation / attestation of affidavits). Treat stamp duty and registration as separate elements and judge each against
the actual term and type of THIS document. Mark elements that the type does not need as not_applicable.
Every element must be distinct - do not list the same requirement twice under different names.
If the document is NOT a legal instrument, the checklist must cover the core formalities every legal instrument needs
(identified parties, date of execution, operative terms / obligations, signatures / execution, governing law or jurisdiction)
so the reader can see why it does not qualify.

Step 3 - For each element give status, importance, evidence and note.
  present = clearly and adequately included; partial = mentioned but vague, incomplete or defective; missing = absent;
  unverifiable = cannot be judged from text (e.g. a visual feature in an OCR transcript); not_applicable = not needed for this type.
  evidence must be copied character-for-character from the document - never paraphrase inside evidence.
{ocr_note}{facts_note}

Step 4 - List up to 8 concrete issues (ambiguities, one-sided or unenforceable terms, missing formalities, inconsistent
dates / amounts / names), each with a severity and a practical recommendation. Do not invent problems; return [] if there are none.

Return JSON with exactly this shape:
{VERIFY_SCHEMA}

DOCUMENT{f' "{filename}"' if filename else ''} - {len(document_text):,} characters{note}:
<<<
{context}
>>>"""
    messages = [
        {"role": "system", "content": VERIFY_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    return call_aipipe_json(messages, max_tokens=3000, temperature=0.1)


def _rules_checklist(signals: dict) -> list:
    items = []
    for key, label in RULE_LABELS.items():
        ev = signals["found"].get(key)
        items.append({
            "element": label,
            "importance": RULE_IMPORTANCE[key],
            "status": "present" if ev else "missing",
            "evidence": ev or "",
            "evidence_verified": bool(ev),
            "note": "Detected by pattern matching." if ev else "No matching wording found in the document.",
            "source": "rules",
        })
    return items


def _score(checklist: list):
    applicable = [c for c in checklist if c["status"] in STATUS_WEIGHT]
    max_pts = sum(IMPORTANCE_WEIGHT[c["importance"]] for c in applicable)
    got = sum(IMPORTANCE_WEIGHT[c["importance"]] * STATUS_WEIGHT[c["status"]] for c in applicable)
    pct = round(100 * got / max_pts) if max_pts else 0
    return pct, applicable


def _assess(profile: dict, checklist: list, pct: int):
    critical_missing = [c["element"] for c in checklist if c["importance"] == "critical" and c["status"] == "missing"]
    if not profile.get("is_legal_document", True):
        dtype = profile.get("document_type") or "non-legal document"
        return ("not_legal",
                f"Not a legal instrument - this appears to be a {dtype}. Legal formalities do not apply, "
                f"so the checklist below shows what it would lack as one.")
    if pct >= 85 and not critical_missing:
        level = "complete"
    elif pct >= 65:
        level = "mostly_complete"
    elif pct >= 40:
        level = "incomplete"
    else:
        level = "inadequate"
    order = ["complete", "mostly_complete", "incomplete", "inadequate"]
    if len(critical_missing) >= 2:
        level = order[max(order.index(level), 2)]
    elif critical_missing:
        level = order[max(order.index(level), 1)]
    if profile.get("category") in ISSUED_CATEGORIES:
        text = {
            "complete": "All the standard fields of this document are present and legible in this copy.",
            "mostly_complete": "Most standard fields are present; some are unclear or missing in this copy.",
            "incomplete": "Several standard fields are missing or unclear in this copy - obtain a clearer or complete copy.",
            "inadequate": "This copy shows few of the fields expected on this document - it cannot be relied on as is.",
        }[level]
    else:
        text = {
            "complete": "Formally complete - all critical elements are present and supported by the text.",
            "mostly_complete": "Largely complete, but some elements are missing or need attention.",
            "incomplete": "Incomplete - important elements are missing or defective.",
            "inadequate": "Inadequate - the document lacks most of the elements expected of this type.",
        }[level]
    if critical_missing:
        text += " Critical gaps: " + ", ".join(critical_missing[:4]) + "."
    return level, text


def _precedents(chunk_results: list, limit: int = 5) -> list:
    best = {}
    for ch in chunk_results or []:
        for case in ch.get("similar_cases") or []:
            if len(re.sub(r"[\W_]+", "", str(case.get("summary") or ""))) < 40:
                continue  # empty / placeholder index rows (e.g. "[]")
            cid = str(case.get("id"))
            score = float(case.get("similarity_score") or 0)
            if cid not in best or score > best[cid]["similarity"]:
                best[cid] = {
                    "id": cid,
                    "similarity": round(score, 4),
                    "summary": re.sub(r"\s+", " ", str(case.get("summary") or "")).strip()[:320],
                    "matched_section": re.sub(r"\s+", " ", str(ch.get("chunk_preview") or "")).strip()[:120],
                }
    return sorted(best.values(), key=lambda x: x["similarity"], reverse=True)[:limit]


def _apply_id_facts(checklist: list, facts: list, issues: list) -> None:
    """Reconcile the checklist with deterministic identifier checks: the model may not mark a
    PAN / Aadhaar number missing when it is plainly in the text, and a number that fails its
    format check is flagged no matter what the model said."""
    for fact in facts or []:
        words = ("pan", "permanent account") if fact["kind"] == "pan" else ("aadhaar", "aadhar", "uid")
        related = [c for c in checklist
                   if any(w in c["element"].lower() for w in words)
                   and re.search(r"\b(number|no|pan|uid)\b", c["element"].lower())
                   and "card" not in c["element"].lower()]
        if related:
            for c in related:
                c["evidence"], c["evidence_verified"] = fact["evidence"], True
                if fact["status"] == "present" and c["status"] in ("missing", "partial", "unverifiable"):
                    c["status"] = "present"
                    c["note"] = fact["note"]
                elif fact["status"] != "present":
                    c["status"] = "partial"
                    c["note"] = fact["note"]
                elif fact["note"] not in c["note"]:
                    c["note"] = (c["note"] + " " if c["note"] else "") + fact["note"]
                c["source"] = "ai+rules"
        else:
            checklist.append({
                "element": fact["element"], "importance": "critical", "status": fact["status"],
                "evidence": fact["evidence"], "evidence_verified": True, "note": fact["note"], "source": "rules",
            })
        if fact["status"] != "present" and not any(fact["evidence"] in (i.get("detail") or "") for i in issues):
            issues.insert(0, {"severity": "high", "title": f"{fact['element']} check failed",
                              "detail": fact["note"] + f" (value read: {fact['evidence']})",
                              "recommendation": "Compare against the original document and verify it online with the issuing authority."})


def run_full_verification(document_text: str, index=None, meta=None, model=None,
                          filename: str = None, max_precedent_chars: int = 8000,
                          source_method: str = None) -> dict:
    """Type-aware verification: an AI review (classification, tailored checklist with verbatim
    evidence, issues) cross-checked against deterministic rules, plus related precedents from the
    FAISS index (via the unchanged run_document_verifier). Falls back to rules if the AI is unavailable."""
    from concurrent.futures import ThreadPoolExecutor

    document_text = document_text or ""
    signals = rule_signals(document_text)
    warnings = []

    if not document_text.strip():
        return {
            "method": "rules", "score_pct": 0, "sufficiency_score": 0, "total_checks": 0,
            "rule_checklist": {}, "checklist": [], "issues": [], "precedents": [],
            "document_profile": {"is_legal_document": False, "document_type": "Empty document", "category": "non_legal"},
            "assessment": "inadequate",
            "assessment_text": "No text could be extracted from this file, so it cannot be verified.",
            "summary": None, "chunks_analyzed": 0, "similar_cases_found": 0,
            "rule_signals": signals, "warnings": ["No extractable text."],
        }

    facts = id_signals(document_text)
    if source_method == "ocr":
        warnings.append("Text was read from a scanned image (OCR). Visual features such as photos, signatures and "
                        "holograms cannot be checked from text and are marked 'Can't verify'.")
    prec_text = document_text[:max_precedent_chars]
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_llm = pool.submit(_llm_verify, document_text, filename, source_method, facts)
        fut_prec = (pool.submit(run_document_verifier, prec_text, index, meta, model)
                    if index is not None and meta is not None and model is not None else None)
        try:
            llm = fut_llm.result()
        except Exception as e:
            llm = None
            warnings.append(f"AI review unavailable ({str(e)[:160]}); showing rule-based checks only.")
        chunk_results = []
        if fut_prec is not None:
            try:
                chunk_results = fut_prec.result().get("chunks", [])
            except Exception as e:
                warnings.append(f"Precedent search failed: {str(e)[:160]}")

    if len(document_text) > max_precedent_chars and chunk_results:
        warnings.append(f"Precedent matching used the first {max_precedent_chars:,} characters of the document.")

    if llm:
        method = "ai+rules"
        profile = _profile(llm.get("document_profile"))
        norm_doc = _norm_text(document_text)
        doc_tokens = set(norm_doc.split())
        checklist = []
        seen = set()
        for raw in _list(llm.get("checklist"), 16):
            if not isinstance(raw, dict) or not _s(raw.get("element")):
                continue
            key = _norm_text(raw.get("element"))
            if key in seen:
                continue
            seen.add(key)
            item = {
                "element": _s(raw.get("element"), 120),
                "importance": _enum(raw.get("importance"), list(IMPORTANCE_WEIGHT), "important"),
                "status": _enum(raw.get("status"), list(STATUS_WEIGHT) + ["unverifiable", "not_applicable"], "missing"),
                "evidence": _s(raw.get("evidence"), 400) or "",
                "note": _s(raw.get("note"), 400) or "",
                "source": "ai",
            }
            item["evidence_verified"] = _evidence_in_document(item["evidence"], norm_doc, doc_tokens)
            # Guard against hallucinated support: 'present' needs a quote that really is in the document.
            if item["status"] == "present" and not item["evidence_verified"]:
                item["status"] = "partial"
                item["note"] = (item["note"] + " " if item["note"] else "") + \
                    "(Downgraded: the supporting text could not be found verbatim in the document - confirm manually.)"
            checklist.append(item)
        if not checklist:
            warnings.append("The AI review returned no checklist; showing rule-based checks.")
            checklist = _rules_checklist(signals)
            method = "rules"
        issues = _obj_list(llm.get("issues"), ["title", "detail", "recommendation", "severity"], 8, 600, required="title")
        for it in issues:
            it["severity"] = _enum(it.get("severity"), ["high", "medium", "low"], "medium")
        sev_rank = {"high": 0, "medium": 1, "low": 2}
        issues.sort(key=lambda x: sev_rank[x["severity"]])
        summary = _s(llm.get("summary"), 1200)
    else:
        method = "rules"
        is_legal = signals["legal_density"] >= 8 or sum(bool(v) for v in signals["found"].values()) >= 4
        profile = {
            "is_legal_document": is_legal,
            "document_type": "Legal document (type not determined)" if is_legal else "Document with little legal language",
            "category": "other_legal" if is_legal else "non_legal",
            "reason": f"Estimated from wording: {signals['legal_density']} legal terms per 1,000 words.",
        }
        checklist = _rules_checklist(signals)
        if facts and not is_legal:
            profile = {"is_legal_document": True, "document_type": "Identity document",
                       "category": "identity_document",
                       "reason": "An Indian identity number was detected in the text."}
            checklist = []
        issues, summary = [], None

    _apply_id_facts(checklist, facts, issues)

    pct, applicable = _score(checklist)
    assessment, assessment_text = _assess(profile, checklist, pct)
    if profile.get("category") in ("identity_document", "non_legal"):
        precedents, chunk_results = [], []  # case law matched on an ID card or CV is noise, not insight
    else:
        precedents = _precedents(chunk_results)

    return {
        "method": method,
        "document_profile": profile,
        "score_pct": pct,
        "assessment": assessment,
        "assessment_text": assessment_text,
        "summary": summary,
        "checklist": checklist,
        "issues": issues,
        "precedents": precedents,
        # Backward-compatible fields
        "sufficiency_score": sum(1 for c in applicable if c["status"] == "present"),
        "total_checks": len(applicable),
        "rule_checklist": {c["element"]: c["status"] == "present" for c in applicable},
        "chunks_analyzed": len(chunk_results),
        "similar_cases_found": sum(len(c.get("similar_cases") or []) for c in chunk_results),
        "rule_signals": {"legal_density": signals["legal_density"], "word_count": signals["word_count"],
                         "found": {k: bool(v) for k, v in signals["found"].items()}},
        "warnings": warnings,
    }

# -----------------------------
# Main Function
# ----------------------------- 
def main():
    print(f"🔄 Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    if torch.cuda.is_available():
        model = model.to(torch.device("cuda"))
        print("✅ Using GPU:", torch.cuda.get_device_name(0))
    else:
        print("⚠️ GPU not found, using CPU")

    try:
        external_index, external_meta = load_index()
        external_available = True
    except Exception as e:
        print(f"⚠️ Could not load external FAISS index: {e}")
        external_available = False

    if os.path.exists(DOCUMENT_PATH):
        print(f"📄 Found {DOCUMENT_PATH}, entering Enhanced Document Mode...")
        document_text = load_document(DOCUMENT_PATH)
        print(f"📄 Document loaded: {len(document_text)} characters")

        if external_available:
            print("🔍 Running document verification...")
            verification_results = run_document_verifier(document_text, external_index, external_meta, model)
            print_verification_results(verification_results, document_text)

        print("✂️ Chunking document...")
        document_chunks = chunk_text(document_text)
        print(f"✂️ Created {len(document_chunks)} chunks")

        if os.path.exists(QUESTION_PATH):
            with open(QUESTION_PATH, "r", encoding="utf-8") as f:
                questions = [q.strip() for q in f if q.strip()]

            for i, question in enumerate(questions, 1):
                print(f"\n🔎 Question {i}/{len(questions)}: {question}")

                external_results = []
                if external_available:
                    external_results = search_external_index(external_index, external_meta, model, question)

                document_results = search_document_chunks(document_chunks, model, question)
                answer = ask_gemini_enhanced(question, external_results, document_results)
                print(f"\n🤖 Enhanced Answer:\n{answer}")
                print("-" * 80)
        else:
            brief_result = run_brief_mode("Brief this legal document with key details", document_text)
            if brief_result:
                print(f"\n📋 STRUCTURED DOCUMENT BRIEF:")
                print("=" * 60)
                print(json.dumps(brief_result, indent=2))
                print("=" * 60)

            summary = ask_gemini_simple(document_text, mode="summary")
            print(f"\n🤖 Document Summary:\n{summary}")

    else:
        if not external_available:
            print("❌ No document provided and external index unavailable. Exiting.")
            return

        print("🔍 Entering Interactive Search Mode...")
        while True:
            query = input("\n🔎 Enter your query (or 'exit'): ").strip()
            if query.lower() == "exit":
                break
            if not query:
                continue
            external_results = search_external_index(external_index, external_meta, model, query)
            answer = ask_gemini_enhanced(query, external_results, [])
            print(f"\n🤖 Answer:\n{answer}")

if __name__ == "__main__":
    main()
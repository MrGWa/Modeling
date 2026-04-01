# Narrative Divergence Analyzer

A computational framework for detecting **narrative divergence** between Georgian and English news media. The pipeline measures semantic similarity, tone, lexical density, and information entropy between two news articles covering the same topic — one in Georgian, one in English.

---

## What It Does

Given two PDFs (one Georgian, one English) on the same news topic, the pipeline produces:

| Output | Description |
|---|---|
| **Divergence Score** | 0 = identical narrative, 100 = completely different |
| **Cosine Similarity** | Raw semantic similarity between article embeddings |
| **Tone Analysis** | Classifies tone as informative / negative / cynical / neutral / alarmist / positive |
| **Shannon Entropy** | Measures vocabulary novelty vs. predictability per article |
| **Lexical Density** | Ratio of unique words — higher means more varied vocabulary |

---

## Architecture

```
Local machine (Windows)          Google Colab (free GPU)
─────────────────────────        ────────────────────────
PDF (Georgian) ──┐               results_local.json
                 ├─ OCR          + kona2-small-3.8B
PDF (English)  ──┘               = tone analysis
        │
        ▼
multilingual-e5-large
(sentence embeddings)
        │
        ▼
divergence score
+ entropy
+ lexical density
        │
        ▼
results_local.json ──────────► final_results.json
```

- **Local step** uses `multilingual-e5-large` for cross-lingual embeddings (~1.1 GB, runs on CPU)
- **Colab step** uses `tbilisi-ai-lab/kona2-small-3.8B` — a Georgian-first LLM — for tone analysis (requires GPU)

---

## Requirements

### System
- Windows 10/11 (64-bit)
- Python 3.11 or 3.12
- [Tesseract OCR v5](https://github.com/UB-Mannheim/tesseract/wiki) with **Georgian (`kat`)** language pack
- Google account (for Colab)

### Python packages
```
pymupdf
sentence-transformers
scipy
numpy
pytesseract
pillow
```

---

## Setup

### 1. Clone the repo

### 2. Create and activate virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install pymupdf sentence-transformers scipy numpy pytesseract pillow
```

### 4. Install Tesseract OCR

Download and run the installer from:
`https://github.com/UB-Mannheim/tesseract/wiki`

During installation, under **Additional language data**, check **Georgian**.

Verify the installation:

```powershell
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs
```

You should see `kat` in the list. If it is missing, manually download `kat.traineddata` from:

`https://github.com/tesseract-ocr/tessdata/raw/main/kat.traineddata`

And place it in `C:\Program Files\Tesseract-OCR\tessdata\`

---

## Usage

### Step 1 — Local analysis

Place your two PDF files in the project root and name them:
- `GEO.pdf` — Georgian article
- `English.pdf` — English article

> PDFs can be scanned or text-based — OCR handles both automatically.

Run the local analysis:

```powershell
.venv\Scripts\activate
python local_analysis.py
```

This produces `results_local.json` with the divergence score, entropy, and lexical density. It also embeds article text for the Colab step. Runtime: ~2–5 minutes depending on PDF size.

**Example output:**
```json
{
  "divergence_score": 5.9,
  "cosine_similarity": 0.9411,
  "interpretation": "0 = identical content, 100 = completely different",
  "entropy": {
    "georgian": 8.232,
    "english": 8.226,
    "delta": 0.006
  },
  "lexical_density": {
    "georgian": 0.771,
    "english": 0.595
  }
}
```

---

### Step 2 — Tone analysis (Google Colab)

1. Open [colab.research.google.com](https://colab.research.google.com) and create a new notebook
2. Go to **Runtime → Change runtime type → T4 GPU → Save**
3. Upload `results_local.json` using the folder icon in the left sidebar
4. Open `colab_tone_analysis.ipynb` from this repo and run all cells in order
5. After completion, download `final_results.json` from the Colab file panel

**Cell 3 (model loading) takes 3–5 minutes** — this is normal.

---

## Output Files

| File | Description |
|---|---|
| `results_local.json` | Local metrics — divergence score, entropy, lexical density, article text |
| `final_results.json` | Complete results including tone analysis from kona2 |

---

## Project Structure

```
narrative-divergence/
│
├── local_analysis.py          # Local pipeline: OCR + embeddings + metrics
├── colab_tone_analysis.ipynb  # Colab notebook: kona2 tone analysis
├── results_local.json         # Generated after running local_analysis.py
├── final_results.json         # Generated after running Colab notebook
├── GEO.pdf                    # Your Georgian article (not tracked by git)
├── English.pdf                # Your English article (not tracked by git)
└── README.md
```

---

## Models Used

| Model | Purpose | Where it runs |
|---|---|---|
| `intfloat/multilingual-e5-large` | Cross-lingual sentence embeddings | Local CPU |
| `tbilisi-ai-lab/kona2-small-3.8B` | Georgian-first LLM for tone analysis | Google Colab GPU |

---

## Known Issues

- **Low char count per page** — if OCR extracts fewer than 200 chars per page, the scan quality may be too low. Try a higher-resolution scan.
- **Tone parse error** — occasionally kona2 returns malformed JSON. Re-run Cell 4 in Colab if this happens.
- **Symlink warning on Windows** — a harmless Hugging Face cache warning. Does not affect results.
- **`embeddings.position_ids UNEXPECTED`** — a harmless model loading message from sentence-transformers. Can be ignored.

---

## Research Context

This tool is a **Proof of Concept** for detecting narrative divergence between Georgian and European news media. It operationalizes three core metrics:

- **Vector similarity** — sentence embeddings mapped into shared high-dimensional space via multilingual-e5
- **Lexical density** — type-token ratio as a proxy for informational richness
- **Shannon entropy** — normalized surprisal as a measure of vocabulary novelty vs. predictability

The goal is to empirically demonstrate the existence of narrative gaps between geographic media regions, as a foundation for large-scale cross-cultural linguistic research.


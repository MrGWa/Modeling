# Narrative Divergence Analyzer

A computational framework for detecting **narrative divergence** between Georgian and English news media. The pipeline measures semantic similarity, tone, lexical density, and information entropy between two news articles covering the same topic — one in Georgian, one in English.

---

## What It Does

Given a Georgian and an English article from the scraped data, the pipeline produces:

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
data/ (scraped JSON files)
        │
        ├── Georgian article (full_text)
        └── English article  (full_text)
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
        results_local.json ──────────► Google Colab (kona2-small-3.8B) ──► final_results.json
```

- **Local step** uses `multilingual-e5-large` for cross-lingual embeddings (~1.1 GB, runs on CPU)
- **Colab step** uses `tbilisi-ai-lab/kona2-small-3.8B` — a Georgian-first LLM — for tone analysis (requires GPU)

---

## Requirements

### System
- Windows 10/11 (64-bit)
- Python 3.11 or 3.12
- Google account (for Colab)

### Python packages
```
sentence-transformers
scipy
numpy
```

Install:
```bash
pip install sentence-transformers scipy numpy
```

---

## Usage

### Step 1 — Configure sources

Open `local_analysis.py` and set the sources and article index at the top:

```python
# Georgian sources: netgazeti, batumelebi, publika_ge, on_ge, radio_tavisupleba
# English  sources: civil_ge, oc_media, georgia_today, factcheck_ge, jamnews
GEO_SOURCE = "netgazeti"
ENG_SOURCE = "civil_ge"

# Article index (0 = most recent)
GEO_ARTICLE_INDEX = 0
ENG_ARTICLE_INDEX = 0
```

### Step 2 — Run local analysis

```bash
cd Modeling
python local_analysis.py
```

First run downloads `multilingual-e5-large` (~1.1 GB). Runtime: ~2–5 minutes.

**Example output:**
```json
{
  "divergence_score": 5.9,
  "cosine_similarity": 0.9411,
  "interpretation": "0 = identical content, 100 = completely different",
  "articles": {
    "georgian": {"source": "netgazeti", "title": "...", "url": "...", "date": "..."},
    "english":  {"source": "civil_ge",  "title": "...", "url": "...", "date": "..."}
  },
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

### Step 3 — Tone analysis (Google Colab)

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
| `results_local.json` | Local metrics — divergence score, entropy, lexical density, article metadata and text |
| `final_results.json` | Complete results including tone analysis from kona2 |

---

## Project Structure

```
Modeling/
├── local_analysis.py          # Local pipeline: embeddings + metrics
├── colab_tone_analysis.ipynb  # Colab notebook: kona2 tone analysis
├── results_local.json         # Generated after running local_analysis.py
├── final_results.json         # Generated after running Colab notebook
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

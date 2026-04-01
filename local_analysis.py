import fitz
import numpy as np
import json
import math
import re
from collections import Counter
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
import pytesseract
from PIL import Image

# ── CONFIG ──────────────────────────────────────────────
GEO_PDF  = "GEO.pdf"
ENG_PDF  = "English.pdf"
TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# ────────────────────────────────────────────────────────

pytesseract.pytesseract.tesseract_cmd = TESSERACT

def extract_text(pdf_path, lang="kat+eng"):
    doc = fitz.open(pdf_path)
    full_text = ""
    print(f"  Extracting {pdf_path} ({len(doc)} pages)...")
    for i, page in enumerate(doc):
        print(f"    OCR page {i+1}/{len(doc)}...", end=" ")
        pix = page.get_pixmap(dpi=300)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        text = pytesseract.image_to_string(img, lang=lang)
        full_text += text + "\n"
        print(f"got {len(text)} chars")
    return full_text

def split_sentences(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 20]

def get_mean_embedding(sentences, model):
    if not sentences:
        raise ValueError("No sentences found — OCR may have failed")
    encoded = model.encode(["passage: " + s for s in sentences])
    return np.mean(encoded, axis=0)

def divergence_score(vec1, vec2):
    sim = 1 - cosine(vec1, vec2)
    return round(float((1 - sim) * 100), 1), round(float(sim), 4)

def shannon_entropy(text):
    words = text.lower().split()
    if not words:
        return 0.0
    total = len(words)
    counts = Counter(words)
    return round(float(-sum((c/total) * math.log2(c/total)
                      for c in counts.values())), 3)

def lexical_density(text):
    words = text.lower().split()
    if not words:
        return 0.0
    return round(float(len(set(words)) / len(words)), 3)

# ── MAIN ────────────────────────────────────────────────
print("\n=== STEP 1: Extracting text via OCR ===")
geo_text = extract_text(GEO_PDF, lang="kat")
eng_text = extract_text(ENG_PDF, lang="eng")

# Sanity check
print(f"\nGeorgian text sample:\n{geo_text[:300]}\n")
print(f"English text sample:\n{eng_text[:300]}\n")

print("=== STEP 2: Loading embedding model ===")
model = SentenceTransformer("intfloat/multilingual-e5-large")

print("=== STEP 3: Splitting sentences ===")
geo_sentences = split_sentences(geo_text)
eng_sentences = split_sentences(eng_text)
print(f"Georgian sentences: {len(geo_sentences)}")
print(f"English sentences:  {len(eng_sentences)}")

print("=== STEP 4: Generating embeddings ===")
geo_vec = get_mean_embedding(geo_sentences, model)
eng_vec = get_mean_embedding(eng_sentences, model)

score, similarity = divergence_score(geo_vec, eng_vec)

print("=== STEP 5: Computing metrics ===")
results = {
    "divergence_score":  score,
    "cosine_similarity": similarity,
    "interpretation":    "0 = identical content, 100 = completely different",
    "entropy": {
        "georgian": shannon_entropy(geo_text),
        "english":  shannon_entropy(eng_text),
        "delta":    round(abs(shannon_entropy(geo_text) -
                             shannon_entropy(eng_text)), 3),
        "note": "Higher = more novel/unpredictable vocabulary"
    },
    "lexical_density": {
        "georgian": lexical_density(geo_text),
        "english":  lexical_density(eng_text),
        "note": "Higher = more varied vocabulary"
    },
    "texts_for_colab": {
        "georgian": geo_text[:3000],
        "english":  eng_text[:3000]
    }
}

print("\n========== RESULTS ==========")
print(json.dumps(
    {k: v for k, v in results.items() if k != "texts_for_colab"},
    ensure_ascii=False, indent=2
))

with open("results_local.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\nSaved to results_local.json")
print("Next: upload results_local.json to Google Colab for tone analysis.")
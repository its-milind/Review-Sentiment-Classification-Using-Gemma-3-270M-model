# Product Review Sentiment Analyzer (Gemma 3 270M)

End-to-end hackathon project:

- Scrape product reviews from **Amazon / Flipkart**
- Classify sentiment: **positive / neutral / negative**
- Generate a short **explanation**
- Uses **Gemma 3 270M** (`google/gemma-3-270m`) as the base model
- Optional **LoRA fine-tuning** + evaluation scripts

## Setup

### 1) Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Hugging Face token (recommended)

Some Gemma checkpoints are gated. Accept the license on Hugging Face and set:

PowerShell:

```powershell
$env:HF_TOKEN="hf_..."
```

## Run the clean HTML UI (recommended for demo)

### Start server

```bash
python server.py
```

### Open in browser

- `http://127.0.0.1:8000`

Important: **Do not double-click `index.html`** (that opens `file://` and scraping will fail). Always open via the server URL above.

## Alternative UI (Streamlit)

```bash
streamlit run app.py
```

## Scraping notes (important)

E-commerce sites sometimes block bots. This project tries:

1. `requests` + `BeautifulSoup` (fast)
2. Optional Selenium fallback (slower, but can help)

In the HTML UI, enable **“Use Selenium fallback”** if you get 0 reviews / blocked warnings.

## Fine-tuning (LoRA) pipeline (optional)

### A) Build a dataset from a URL

```bash
python scripts/build_dataset.py --url "<amazon_or_flipkart_url>" --out data/reviews.csv --pages 3
```

### B) Fine-tune Gemma 3 270M (LoRA)

Your training CSV should contain:
- `text` (review text)
- `label` (positive/neutral/negative)
- optional: `title`, `explanation`

```bash
python scripts/fine_tune_lora.py ^
  --base_model google/gemma-3-270m ^
  --train_csv data/reviews.csv ^
  --output_dir outputs/gemma3-270m-sentiment-lora
```

### C) Evaluate

```bash
python scripts/evaluate.py --model outputs/gemma3-270m-sentiment-lora --test_csv data/reviews.csv
```

## Legal / ethical

Scrape only public pages you’re allowed to access and respect site terms.


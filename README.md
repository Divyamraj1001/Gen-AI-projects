# Findly — AI E-Commerce Product Discovery System

A beginner-friendly academic project that uses **semantic search**, **Sentence Transformers**, and **FAISS** to find products from natural-language descriptions.

## Features
- Search products by meaning, not only exact keywords
- Local sentence embeddings using `all-MiniLM-L6-v2`
- FAISS vector index with cosine-similarity ranking
- Category, price, and rating filters
- Relevance, price, and rating sorting
- Streamlit web interface
- Included sample product catalog (30 products)
- No paid API key or `.env` file required

## Requirements
- Windows 10/11, macOS, or Linux
- Python 3.10 or 3.11 recommended
- Internet connection for the first model download

## Run on Windows (PowerShell)

1. Extract the ZIP file.
2. Open PowerShell in the extracted `ai_ecommerce_product_discovery` folder.
3. Create a virtual environment:

```powershell
py -3.11 -m venv .venv
```

4. Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the same terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

5. Upgrade pip and install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

6. Start the application:

```powershell
streamlit run app.py
```

The browser should open at `http://localhost:8501`.

## Run on macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Example searches
- comfortable shoes for long-distance walking
- something useful for online classes and video meetings
- portable device for backing up photos and project files
- equipment for home workouts
- a quiet study setup for working at night
- a travel-friendly way to keep coffee hot

## Project structure

```text
ai_ecommerce_product_discovery/
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── products.csv
```

## How FAISS is used
1. Each product's name, category, subcategory, and description are combined.
2. Sentence Transformers encodes the text into a dense vector.
3. Vectors are normalized and added to `faiss.IndexFlatIP`.
4. The user's query is encoded with the same model.
5. FAISS returns the nearest vectors. With normalized vectors, inner product is cosine similarity.

## Notes / troubleshooting
- The first launch downloads the embedding model and may take a few minutes.
- Keep the terminal open while using the app.
- If `faiss-cpu` installation fails, use Python 3.10 or 3.11 in a fresh virtual environment.
- On Windows, install packages from a regular PowerShell terminal, not inside the Python `>>>` prompt.
- This is a demo catalog, not a live store: it does not process payments or place orders.

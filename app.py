import os
import numpy as np
import pandas as pd
import streamlit as st
import faiss
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Findly | Smart Product Discovery", page_icon="🛍️", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "products.csv")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

@st.cache_data
def load_products():
    data = pd.read_csv(DATA_PATH)
    data["search_text"] = (
        data["name"].fillna("") + ". " +
        data["category"].fillna("") + ". " +
        data["subcategory"].fillna("") + ". " +
        data["description"].fillna("")
    )
    return data

@st.cache_resource(show_spinner="Loading semantic search model (first run downloads it)...")
def load_model():
    return SentenceTransformer(MODEL_NAME)

@st.cache_resource(show_spinner="Building FAISS vector index...")
def build_index(texts_tuple):
    model = load_model()
    vectors = model.encode(list(texts_tuple), convert_to_numpy=True, normalize_embeddings=True)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

products = load_products()
model = load_model()
index = build_index(tuple(products["search_text"].tolist()))

st.markdown("""
<style>
.stApp {
    background: #f5f7ff !important;
    color: #555b6e !important;
}

/* Main page text */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp p,
.stApp label,
.stMarkdown,
.stCaption,
.stText,
[data-testid="stMarkdownContainer"] {
    color: #626b7d !important;
    opacity: 1 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #222222 !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #f0f0f0 !important;
}

/* Input box */
.stTextInput input {
    background: #ffffff !important;
    color: #555b6e !important;
    border: 1px solid #c3cada !important;
}

.stTextInput input::placeholder {
    color: #929aaa !important;
    opacity: 1 !important;
}

/* Dropdown */
.stSelectbox div,
.stSelectbox span {
    color: #e5e5e5 !important;
}

/* Product cards */
.product {
    background: #ffffff !important;
    color: #626b7d !important;
    opacity: 1 !important;
}

.product h3 {
    color: #596477 !important;
}

.product p {
    color: #737d8f !important;
}

/* Buttons */
.stButton button {
    background: #d83f50 !important;
    color: #ffffff !important;
    opacity: 1 !important;
    border: none !important;
}

.stButton button:hover {
    background: #bd3042 !important;
    color: #ffffff !important;
}

/* Info messages */
[data-testid="stAlert"] {
    background: #e5ebf5 !important;
    color: #626b7d !important;
}

[data-testid="stAlert"] p {
    color: #626b7d !important;
}

/* Slider text */
.stSlider p,
.stSlider label,
.stSlider span {
    color: #aab4c5 !important;
    opacity: 1 !important;
}

/* Section headings */
h1, h2, h3 {
    color: #596477 !important;
}

/* Caption text */
small,
.stCaption,
[data-testid="stCaptionContainer"] p {
    color: #828da0 !important;
    opacity: 1 !important;
}

/* Slider values */
[data-testid="stSlider"] [data-testid="stMarkdownContainer"] {
    color: #aab4c5 !important;
}
</style>
<div class="hero">
<h1>🛍️ Findly</h1>
<p>Discover products by describing what you need — not by guessing keywords.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Refine results")
    categories = ["All"] + sorted(products["category"].unique().tolist())
    category = st.selectbox("Category", categories)
    max_price = int(products["price_inr"].max())
    price_limit = st.slider("Maximum price (₹)", 0, max_price, max_price, step=100)
    min_rating = st.slider("Minimum rating", 0.0, 5.0, 0.0, step=0.5)
    sort_by = st.selectbox("Sort results", ["Relevance", "Price: low to high", "Price: high to low", "Rating"])

st.markdown("### What are you looking for?")
query = st.text_input(
    "Describe the product in your own words",
    placeholder="e.g. comfortable shoes for long walks, or a quiet setup for online classes",
    label_visibility="collapsed"
)
search_clicked = st.button("🔎 Find matching products", type="primary", use_container_width=False)

if not query.strip():
    st.info("Try a natural-language search such as **'something to help me study comfortably at night'**.")
    st.markdown("### Popular discoveries")
    display = products.sort_values("rating", ascending=False).head(6)
    scores = None
else:
    q_vector = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    q_vector = np.asarray(q_vector, dtype="float32")
    distances, indices = index.search(q_vector, len(products))
    ranked = products.iloc[indices[0]].copy()
    ranked["similarity"] = distances[0]
    display = ranked
    scores = True

if category != "All":
    display = display[display["category"] == category]
display = display[(display["price_inr"] <= price_limit) & (display["rating"] >= min_rating)]

if sort_by == "Price: low to high":
    display = display.sort_values("price_inr")
elif sort_by == "Price: high to low":
    display = display.sort_values("price_inr", ascending=False)
elif sort_by == "Rating":
    display = display.sort_values("rating", ascending=False)

st.markdown(f"### {'Search results' if query.strip() else 'Popular discoveries'}")
st.caption(f"{len(display)} products match your filters. Semantic similarity understands related meanings, not only exact words.")

if display.empty:
    st.warning("No products match these filters. Try increasing the price limit or lowering the minimum rating.")
else:
    cols = st.columns(3)
    for i, (_, p) in enumerate(display.iterrows()):
        score_html = f'<span class="score">Match · {max(0, min(100, int(float(p.get("similarity", 0))*100)))}%</span>' if scores else '<span class="score">Popular pick</span>'
        with cols[i % 3]:
            st.markdown(f"""
            <div class="product">
              <div class="emoji">{p['emoji']}</div>
              <h3>{p['name']}</h3>
              <div class="muted">{p['category']} · {p['subcategory']}</div>
              <p>{p['description']}</p>
              <div class="price">₹{int(p['price_inr']):,}</div>
              <div>⭐ {p['rating']} &nbsp; {score_html}</div>
            </div>
            """, unsafe_allow_html=True)
            with st.expander("Product details"):
                st.write(p["description"])
                st.write(f"Product ID: {p['product_id']}")
                st.write(f"Category: {p['category']} / {p['subcategory']}")

st.divider()
with st.expander("How this project works"):
    st.markdown("""
    1. Product name, category and description are combined into searchable text.
    2. Sentence Transformers converts each product description into an embedding vector.
    3. FAISS stores the vectors in an `IndexFlatIP` index. Vectors are normalized, so inner product is cosine similarity.
    4. Your query is embedded using the same model.
    5. FAISS retrieves the closest product vectors, which are then filtered and displayed.

    **This demo uses local embeddings and does not require an LLM API key.** The first launch downloads the embedding model once.
    """)
st.caption("Findly · Academic demo project · Semantic search powered by Sentence Transformers + FAISS")

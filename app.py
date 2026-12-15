import html
from urllib.parse import quote_plus

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.set_page_config(page_title="What goes with it? | AI Product Recommender", page_icon="🥭")

PALETTE = ["#E4572E", "#F5A623", "#2E9E6B", "#3A86FF", "#9B5DE5", "#EF476F", "#00A6A6", "#8D6E63"]

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'DM Sans', sans-serif; }
.stApp { background: #F4FAF6; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 720px; padding-top: 1.2rem; }

.hero { background: #0E3B33; color: #fff; border-radius: 28px 28px 28px 6px; padding: 26px 22px 24px; margin-bottom: 20px; }
.hero h1 { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 2.1rem; line-height: 1.05; margin: 0 0 10px; color: #fff; letter-spacing: -0.02em; }
.hero p { margin: 0; color: #BFE5D6; font-size: 1rem; line-height: 1.45; max-width: 46ch; }

.section { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.35rem; color: #0E3B33; margin: 22px 0 6px; }
.hint { color: #5B7A70; font-size: 0.9rem; margin: 0 0 8px; }

.card { --c: #2E9E6B; display: flex; align-items: center; gap: 14px; background: color-mix(in srgb, var(--c) 9%, white); border: 2px solid color-mix(in srgb, var(--c) 35%, white); border-radius: 20px 20px 20px 6px; padding: 14px; margin: 10px 0; color: #14302A; }
.ring { flex: none; width: 54px; height: 54px; border-radius: 50%; background: conic-gradient(var(--c) calc(var(--p) * 1%), color-mix(in srgb, var(--c) 18%, white) 0); display: grid; place-items: center; }
.ring span { width: 42px; height: 42px; border-radius: 50%; background: #fff; display: grid; place-items: center; font-weight: 700; font-size: 0.82rem; color: var(--c); }
.body { flex: 1; min-width: 0; }
.cat { display: inline-block; background: var(--c); color: #fff; font-size: 0.72rem; font-weight: 700; padding: 2px 9px; border-radius: 20px; margin-bottom: 5px; }
.name { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.08rem; line-height: 1.2; }
.brand { color: #5B7A70; font-size: 0.85rem; margin-top: 2px; }
.tag { flex: none; background: #FFC93C; color: #3B2A00; font-weight: 800; font-size: 0.95rem; padding: 6px 12px 6px 16px; clip-path: polygon(12px 0, 100% 0, 100% 100%, 12px 100%, 0 50%); }

.pick { background: #0E3B33; border: 2px solid #0E3B33; color: #fff; }
.pick .name { font-size: 1.25rem; }
.pick .brand { color: #BFE5D6; }
.pick .cat { background: #FFC93C; color: #3B2A00; }
.pick .tag { background: #FFC93C; }
.go { display: inline-block; margin-top: 8px; font-weight: 700; font-size: 0.88rem; text-decoration: underline; text-underline-offset: 3px; }
.card a.go, .card a.go:visited { color: var(--c) !important; }
.card.pick a.go, .card.pick a.go:visited { color: #FFC93C !important; }
.empty { background: #fff; border: 2px dashed #9CC9B8; border-radius: 16px; padding: 16px; color: #3C5F55; }
</style>
<div class="hero">
  <h1>Found something you like? See what goes with it.</h1>
  <p>Search 28,000+ grocery products. We suggest similar items from the same aisle, ranked by how closely they match.</p>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_data():
    df = pd.read_csv("BigBasket Products.csv")
    df.columns = df.columns.str.strip().str.lower()
    df = df.dropna(subset=["product"]).drop_duplicates(subset=["product"])
    df = df.reset_index(drop=True)
    for col in ["category", "sub_category", "brand", "type", "description"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("")
    df["text"] = (
        df["category"] + " " + df["sub_category"] + " " + df["brand"] + " "
        + df["type"] + " " + df["description"] + " " + df["product"]
    )
    matrix = TfidfVectorizer(stop_words="english", max_features=20000).fit_transform(df["text"])
    colors = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(sorted(df["category"].unique()))}
    return df, matrix, colors


def card(row, color, pct=None, pick=False):
    cls = "card pick" if pick else "card"
    ring = f'<div class="ring" style="--p:{pct}"><span>{pct}%</span></div>' if pct is not None else ""
    brand = f'<div class="brand">by {html.escape(str(row["brand"]))}</div>' if row["brand"] else ""
    price = ""
    if "sale_price" in row.index and pd.notna(row["sale_price"]):
        try:
            amount = f'{float(row["sale_price"]):,.2f}'
            price = f'<div class="tag">₹{amount.removesuffix(".00")}</div>'
        except (TypeError, ValueError):
            price = ""
    url = "https://www.bigbasket.com/ps/?q=" + quote_plus(str(row["product"]))
    link = f'<a class="go" href="{url}" target="_blank" rel="noopener noreferrer">View on BigBasket</a>'
    return (
        f'<div class="{cls}" style="--c:{color}">{ring}<div class="body">'
        f'<span class="cat">{html.escape(str(row["category"]))}</span>'
        f'<div class="name">{html.escape(str(row["product"]))}</div>{brand}{link}</div>{price}</div>'
    )


df, matrix, colors = load_data()

category = st.selectbox("Category", ["All categories"] + sorted(df["category"].unique()))
query = st.text_input("Search a product", "milk", placeholder="Try milk, rice, shampoo")

pool = df if category == "All categories" else df[df["category"] == category]
matches = pool[pool["product"].str.contains(query, case=False, na=False, regex=False)].head(50)

if matches.empty:
    st.markdown(
        '<div class="empty">No products match that search. Try a shorter word, or switch to All categories.</div>',
        unsafe_allow_html=True,
    )
else:
    choice = st.selectbox("Choose from the results", matches["product"])
    idx = matches[matches["product"] == choice].index[0]

    st.markdown('<div class="section">Your pick</div>', unsafe_allow_html=True)
    st.markdown(card(df.loc[idx], colors[df.loc[idx, "category"]], pick=True), unsafe_allow_html=True)

    scores = linear_kernel(matrix[idx], matrix).ravel()
    scores = scores * (df["category"] == df.loc[idx, "category"]).values
    scores[idx] = -1
    top = scores.argsort()[::-1][:5]

    st.markdown('<div class="section">Goes well with</div>', unsafe_allow_html=True)
    st.markdown('<p class="hint">The ring shows how closely each item matches.</p>', unsafe_allow_html=True)
    for i in top:
        row = df.iloc[i]
        st.markdown(
            card(row, colors[row["category"]], int(max(scores[i], 0) * 100)),
            unsafe_allow_html=True,
        )

st.markdown('<p class="hint" style="margin-top:28px">Found a bug or have an idea? Open an issue on the GitHub repo.</p>', unsafe_allow_html=True)

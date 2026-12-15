import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.set_page_config(page_title="AI Product Recommender", page_icon="🛒")
st.title("🛒 AI Product Recommender")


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
    return df, matrix


df, matrix = load_data()

query = st.text_input("Search for a product", "milk")
matches = df[df["product"].str.contains(query, case=False, na=False)].head(50)

if matches.empty:
    st.warning("No products found. Try another word.")
else:
    choice = st.selectbox("Pick a product", matches["product"])
    idx = matches[matches["product"] == choice].index[0]
    scores = linear_kernel(matrix[idx], matrix).ravel()
    top = scores.argsort()[::-1][1:6]

    st.subheader("You may also like")
    for i in top:
        row = df.iloc[i]
        line = f"**{row['product']}**"
        if row["brand"]:
            line += f" by {row['brand']}"
        line += f" ({row['category']}), match {scores[i]:.0%}"
        if "sale_price" in df.columns:
            line += f", ₹{row['sale_price']}"
        st.write(line)

st.divider()
st.write("Found a bug or have an idea? Open an issue on GitHub.")

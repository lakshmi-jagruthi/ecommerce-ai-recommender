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

categories = ["All"] + sorted(df["category"].unique())
category = st.selectbox("Category", categories)
query = st.text_input("Search for a product", "milk")

pool = df if category == "All" else df[df["category"] == category]
matches = pool[pool["product"].str.contains(query, case=False, na=False)].head(50)

if matches.empty:
    st.warning("No products found. Try another word or category.")
else:
    choice = st.selectbox("Pick a product", matches["product"])
    idx = matches[matches["product"] == choice].index[0]

    scores = linear_kernel(matrix[idx], matrix).ravel()
    same_category = (df["category"] == df.loc[idx, "category"]).values
    scores = scores * same_category
    scores[idx] = -1
    top = scores.argsort()[::-1][:5]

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

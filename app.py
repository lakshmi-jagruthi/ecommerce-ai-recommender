import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("AI Product Recommender")

df = pd.read_csv("products.csv")
df["text"] = df["category"] + " " + df["description"]
matrix = TfidfVectorizer(stop_words="english").fit_transform(df["text"])
similarity = cosine_similarity(matrix)

choice = st.selectbox("Pick a product", df["name"])
idx = df[df["name"] == choice].index[0]
top = sorted(enumerate(similarity[idx]), key=lambda x: x[1], reverse=True)[1:4]

st.subheader("You may also like")
for i, score in top:
    st.write(f"**{df.iloc[i]['name']}** ({df.iloc[i]['category']}), match {score:.0%}")

st.divider()
st.write("Found a bug or have an idea? Open an issue on GitHub.")

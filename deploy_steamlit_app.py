# ===========================================
# 📦 Amazon Product Recommendation App
# ===========================================

# --- Imports ---
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt


# ===========================================
# 1. Load & Preprocess Data
# ===========================================
@st.cache_data
def load_data():
    df = pd.read_csv("amazon.csv")

    # Drop rows with missing values in critical columns
    df = df.dropna(subset=["product_name", "review_content", "actual_price", "category"])

    # Remove empty reviews
    df = df[df['review_content'].str.strip().astype(bool)]

    # Clean and convert actual_price column
    df['actual_price'] = (
        df['actual_price']
        .astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    df['actual_price'] = pd.to_numeric(df['actual_price'], errors='coerce')

    # Drop rows with invalid price
    df = df.dropna(subset=["actual_price"])
    return df.reset_index(drop=True)

df = load_data()


# ===========================================
# 2. TF-IDF Similarity Matrix
# ===========================================
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['review_content'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)


# ===========================================
# 3. Recommendation Function
# ===========================================
def get_recommendations(product_name, price_range=None, category=None, top_n=5):
    idx = df[df['product_name'] == product_name].index
    if idx.empty:
        return pd.DataFrame()
    idx = idx[0]

    sim_scores = sorted(
        list(enumerate(cosine_sim[idx])),
        key=lambda x: x[1],
        reverse=True
    )[1:]

    recommended = df.iloc[[i[0] for i in sim_scores]]

    # Apply filters
    if price_range:
        recommended = recommended[
            (recommended['actual_price'] >= price_range[0]) &
            (recommended['actual_price'] <= price_range[1])
        ]
    if category and category != "All":
        recommended = recommended[recommended['category'] == category]

    return recommended[['product_name', 'actual_price', 'category', 'review_content']].head(top_n)


# ===========================================
# 4. Streamlit App Layout
# ===========================================
st.set_page_config(page_title="Amazon Product Recommender", layout="wide")
st.title("🛒 Amazon Product Recommendation Engine")

# --- Sidebar Filters ---
st.sidebar.header("📦 Product Filters")
product_list = df['product_name'].unique()
selected_product = st.sidebar.selectbox("Select a product", product_list)

min_price = int(df['actual_price'].min())
max_price = int(df['actual_price'].max())
price_range = st.sidebar.slider("Price Range", min_price, max_price, (min_price, max_price))

category_list = ["All"] + sorted(df['category'].dropna().unique().tolist())
selected_category = st.sidebar.selectbox("Category", category_list)

top_n = st.sidebar.slider("Number of recommendations", 1, 10, 5)


# --- Recommendation Display ---
if st.sidebar.button("🔍 Recommend Similar Products"):
    results = get_recommendations(
        selected_product,
        price_range=price_range,
        category=selected_category,
        top_n=top_n
    )

    sort_option = st.selectbox("Sort by", ["None", "Price: Low to High", "Price: High to Low"])
    if sort_option == "Price: Low to High":
        results = results.sort_values(by="actual_price", ascending=True)
    elif sort_option == "Price: High to Low":
        results = results.sort_values(by="actual_price", ascending=False)

    if results.empty:
        st.warning("No similar products found with current filters.")
    else:
        st.subheader(f"Top {top_n} Similar Products to:")
        st.markdown(f"### 👉 {selected_product}")
        st.dataframe(results, use_container_width=True)
        st.download_button("⬇️ Download Results as CSV", results.to_csv(index=False), "filtered_products.csv")


# ===========================================
# 5. Product Name Search
# ===========================================
st.markdown("### 🔎 Search Products by Name")
search_input = st.text_input("Type any keyword to search in product name")

if search_input:
    search_df = df[df["product_name"].str.contains(search_input, case=False, na=False)]
    st.write(f"Found {len(search_df)} matching products.")
    st.dataframe(search_df[['product_name', 'actual_price', 'category']], use_container_width=True)

# ===========================================
# 6. 🔗 Product Details Panel 
# ===========================================
st.subheader("🎯 Product-Based Recommendations")

# Product selector
product_name = st.selectbox("🔍 Choose a product to get recommendations", df['product_name'].unique())

# Category filter (optional)
category_filter = st.selectbox("📂 Filter by category", ["All"] + sorted(df['category'].dropna().unique()))

# Price range filter (slider)
price_min = float(df['actual_price'].min())
price_max = float(df['actual_price'].max())
price_range = st.slider("💸 Price range filter", min_value=price_min, max_value=price_max, value=(price_min, price_max))

# Get recommended products based on user input
recommended_df = get_recommendations(
    product_name=product_name,
    price_range=(price_range[0], price_range[1]),
    category=category_filter
)

# Display recommendations
if not recommended_df.empty:
    for _, row in recommended_df.iterrows():
        with st.expander(f"🛍️ {row['product_name']}"):
            st.markdown(f"**💰 Price:** ${row['actual_price']}")
            st.markdown(f"**📂 Category:** {row['category']}")
            st.markdown("**📝 Review:**")
            st.write(row['review_content'] if pd.notna(row['review_content']) else "No review available.")
else:
    st.warning("😕 No recommendations found for the selected filters.")

# ===========================================
# 7. 📊 Average Price per Category
# ===========================================
st.markdown("### 📊 Average Price per Product Category")

def shorten(text, max_len=15):
    return text if len(text) <= max_len else text[:max_len] + "..."

price_chart_df = df.groupby("category")["actual_price"].mean().reset_index()
price_chart_df["category"] = price_chart_df["category"].apply(shorten)

fig = px.bar(price_chart_df, x="category", y="actual_price", title="Average Price by Category")
fig.update_layout(xaxis_tickangle=-45, height=600)
st.plotly_chart(fig, use_container_width=True)


# ===========================================
# 8. 🏆 Top 5 Expensive Products per Category
# ===========================================
st.markdown("### 🏆 Top 5 Expensive Products per Category")

top5 = df.groupby('category', group_keys=False).apply(lambda g: g.nlargest(5, 'actual_price'))
top5['short_product'] = top5['product_name'].apply(lambda x: x[:20] + "..." if len(x) > 20 else x)
top5['short_category'] = top5['category'].apply(lambda x: x[:25] + "..." if len(x) > 25 else x)

fig = px.bar(
    top5,
    x='short_product',
    y='actual_price',
    facet_col='short_category',
    color='short_category',
    title="Top 5 Most Expensive Products by Category",
    labels={"short_product": "Product", "actual_price": "Price"},
    height=600
)
fig.update_layout(showlegend=False, margin=dict(t=60, b=150))
fig.update_xaxes(tickangle=45)
st.plotly_chart(fig, use_container_width=True)


# ===========================================
# 9. 📈 Price Distribution (with KDE)
# ===========================================
st.markdown("### 📈 Product Price Distribution")

show_outliers = st.checkbox("Show Outliers", value=True)
filtered_df = df if show_outliers else df[df["actual_price"] <= df["actual_price"].quantile(0.99)]

mean_price = filtered_df["actual_price"].mean()
median_price = filtered_df["actual_price"].median()

fig, ax = plt.subplots(figsize=(10, 6))
sns.histplot(filtered_df["actual_price"], bins=50, kde=True, ax=ax, color='skyblue')
ax.axvline(mean_price, color='red', linestyle='--', label=f"Mean: ₹{mean_price:.2f}")
ax.axvline(median_price, color='green', linestyle='--', label=f"Median: ₹{median_price:.2f}")
ax.set_title("Price Distribution with KDE, Mean, and Median")
ax.set_xlabel("Actual Price")
ax.set_ylabel("Count")
ax.legend()
st.pyplot(fig)


# ===========================================
# 10. 📂 Product Count per Category
# ===========================================
st.markdown("### 📂 Number of Products per Category")

category_counts = df['category'].value_counts().reset_index()
category_counts.columns = ['Category', 'Count']
category_counts['short_category'] = category_counts['Category'].apply(lambda x: x[:25] + "..." if len(x) > 25 else x)

fig = px.bar(
    category_counts,
    x='Count',
    y='short_category',
    orientation='h',
    title="🧾 Number of Products per Category",
    color='Count',
    color_continuous_scale='blues',
    height=600
)
fig.update_layout(yaxis=dict(tickfont=dict(size=10)))
st.plotly_chart(fig, use_container_width=True)


# ===========================================
# 11. 📌 Product Rating Histogram
# ===========================================

# 11-1 :  Rating distribution 
st.subheader("⭐ Rating Distribution")

# Convert rating and rating_count to numeric (ignore errors)
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["rating_count"] = pd.to_numeric(df["rating_count"],errors="coerce")
# Filter valid ratings only (non-null and > 0)
filtered_rating_df = df[df["rating"].notna() & (df["rating"] > 0)]

# Plot histogram
fig = px.histogram(
    filtered_rating_df,
    x="rating",
    nbins=10,
    title="Distribution of Product Ratings",
    labels={"rating": "Rating"},
    color_discrete_sequence=["#1f77b4"]
)

fig.update_layout(
    xaxis_title="Rating",
    yaxis_title="Number of Products",
    bargap=0.1,
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)

# 11 - 2 Review Count per Rating 
st.subheader("🗳️ Review Count per Rating :")

# Group by rating and calculate additional info
rating_summary = df.groupby("rating").agg(
    total_reviews=("rating_count", "sum"),
    product_count=("product_name", "count"),
    avg_price=("actual_price", "mean")
).reset_index()

# Drop rows with missing ratings (optional)
rating_summary = rating_summary[rating_summary["rating"].notna()]

# Create bar chart with hover tooltips
review_fig = px.bar(
    rating_summary,
    x="rating",
    y="total_reviews",
    title="Total Number of Reviews by Rating",
    labels={"rating": "Rating", "total_reviews": "Total Review Count"},
    color_discrete_sequence=["#ff7f0e"],
    hover_data={
        "product_count": True,
        "avg_price": ':.2f'  # Format avg_price to 2 decimal places
    }
)

review_fig.update_layout(
    xaxis_title="Rating",
    yaxis_title="Total Reviews",
    template="plotly_white",
    bargap=0.2
)

st.plotly_chart(review_fig, use_container_width=True)

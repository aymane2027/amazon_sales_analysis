# ------------------------------------------------------------------------------
# 0. Imports
# ------------------------------------------------------------------------------
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# ------------------------------------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------------------------------------
file_path = r"C:\Users\hp\.cache\kagglehub\datasets\karkavelrajaj\amazon-sales-dataset\versions\1\amazon.csv"
df = pd.read_csv(file_path)

# ------------------------------------------------------------------------------
# 2. Preprocessing
# ------------------------------------------------------------------------------

# Drop rows with missing reviews
df = df.dropna(subset=['review_content'])

# ------------------------------------------------------------------------------
# 3. TF-IDF Vectorization
# ------------------------------------------------------------------------------

# Create a TF-IDF Vectorizer object and remove English stopwords
tfidf = TfidfVectorizer(stop_words='english')

# Fit and transform the review content
tfidf_matrix = tfidf.fit_transform(df['review_content'])

# ------------------------------------------------------------------------------
# 4. Cosine Similarity Matrix
# ------------------------------------------------------------------------------

# Compute cosine similarity between all product reviews
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# ------------------------------------------------------------------------------
# 5. Index Mapping
# ------------------------------------------------------------------------------

# Create a reverse map from product names to DataFrame indices
indices = pd.Series(df.index, index=df['product_name']).drop_duplicates()

# ------------------------------------------------------------------------------
# 6. Recommendation Function
# ------------------------------------------------------------------------------

def get_recommendations(product_name, cosine_sim=cosine_sim):
    if product_name not in indices:
        print("❌ Product not found.")
        return []
    
    idx = indices[product_name]

    # Get similarity scores for all products with the given product
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort products based on similarity score (highest first)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get indices of top 5 similar products (excluding the product itself)
    sim_scores = sim_scores[1:6]
    product_indices = [i[0] for i in sim_scores]

    return df[['product_name', 'review_content']].iloc[product_indices]

# ------------------------------------------------------------------------------
# 7. Test the Recommendation System
# ------------------------------------------------------------------------------

target_product = "Samsung 108 cm (43 inches) Crystal 4K Neo Series Ultra HD Smart LED TV UA43AUE65AKXXL (Black)"

print(f"📦 Recommendations for:\n→ {target_product}\n")
recommendations = get_recommendations(target_product)
print(recommendations)

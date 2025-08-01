# ------------------------------------------------------------------------------
# 0. Imports
# ------------------------------------------------------------------------------
import pandas as pd 
import matplotlib.pylab as plt 
import seaborn as sns 
from functions import save_plot

# ------------------------------------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------------------------------------
file_path = r"C:\Users\hp\.cache\kagglehub\datasets\karkavelrajaj\amazon-sales-dataset\versions\1\amazon.csv"
df = pd.read_csv(file_path)

# ------------------------------------------------------------------------------
# 2. Basic Information
# ------------------------------------------------------------------------------
print("="*60)
print(f"Shape of dataset: {df.shape}")
print("-"*60)
print(df.head())
print("="*60)

print("Data Types and Non-Null Counts:\n")
print(df.info())
print("="*60)

print("Missing Values per Column:\n")
print(df.isnull().sum())
print("-"*60)

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
df.drop_duplicates(inplace=True)
df.dropna(subset=['product_id', 'rating', 'actual_price', 'discounted_price'], inplace=True)

# ------------------------------------------------------------------------------
# 4. Clean Price Columns
# ------------------------------------------------------------------------------

def clean_price(val):
    if isinstance(val, str):
        val = val.replace("₹", "").replace(",", "").strip()
    try:
        return float(val)
    except:
        return None

df['actual_price'] = df['actual_price'].apply(clean_price)
df['discounted_price'] = df['discounted_price'].apply(clean_price)

# ------------------------------------------------------------------------------
# 5. Clean Discount Percentage Column
# ------------------------------------------------------------------------------
df['discount_percentage'] = df['discount_percentage'].str.replace('%', '')
df['discount_percentage'] = pd.to_numeric(df['discount_percentage'], errors='coerce')

# ------------------------------------------------------------------------------
# 6. Clean Rating Column
# ------------------------------------------------------------------------------

def clean_rating(r):
    try:
        return float(str(r).split()[0])
    except:
        return None

df['rating'] = df['rating'].apply(clean_rating)

# ------------------------------------------------------------------------------
# 7. Clean Rating Count Column
# ------------------------------------------------------------------------------
df['rating_count'] = df['rating_count'].astype(str).str.replace(",", "")
df['rating_count'] = pd.to_numeric(df['rating_count'], errors='coerce')

# ------------------------------------------------------------------------------
# 8. Final Data Check
# ------------------------------------------------------------------------------
print("Updated Data Info:\n")
print(df.info())
print("="*60)

print("Summary Statistics:\n")
print(df.describe())

# ------------------------------------------------------------------------------
# 9. Dataset Overview: Unique IDs
# ------------------------------------------------------------------------------
print("Unique products:", df['product_id'].nunique())
print("Unique users:", df['user_id'].nunique())
print("Unique reviews:", df['review_id'].nunique())

# ------------------------------------------------------------------------------
# 10. Top Categories and Products
# ------------------------------------------------------------------------------
print("Top 10 Categories:")
print(df['category'].value_counts().head(10))

top_reviewed = df.groupby('product_name')['rating_count'] \
                 .sum() \
                 .sort_values(ascending=False) \
                 .head(10)

print("\nTop 10 Products with Most Ratings:")
print(top_reviewed)

# ------------------------------------------------------------------------------
# 11. Average Metrics by Category
# ------------------------------------------------------------------------------
avg_rating_category = df.groupby('category')['rating'].mean().sort_values(ascending=False)
print("\nAverage Rating by Category:")
print(avg_rating_category)

price_discount = df.groupby('category')[['actual_price', 'discounted_price', 'discount_percentage']] \
                   .mean().round(2)
print("\nAverage Price & Discount by Category:")
print(price_discount)

# ------------------------------------------------------------------------------
# 12. Visualization: Top 10 Categories
# ------------------------------------------------------------------------------
fig1 = plt.figure(figsize=(10, 6))
top_categories = df['category'].value_counts().head(10)
sns.set(style="whitegrid")
top_categories.plot(kind='barh', color='skyblue')
plt.title("Top 10 Product Categories")
plt.xlabel("Number of Products")
plt.ylabel("Category")
plt.gca().invert_yaxis()
plt.tight_layout()
save_plot(fig1, 'Top_10_categories.png')
plt.show()

# ------------------------------------------------------------------------------
# 13. Visualization: Price Distribution (Before/After Discount)
# ------------------------------------------------------------------------------
fig2 = plt.figure(figsize=(12, 5))
sns.histplot(df['actual_price'], bins=50, color='orange', label='Actual Price', kde=True)
sns.histplot(df['discounted_price'], bins=50, color='green', label='Discounted Price', kde=True)
plt.title("Price Distribution Before and After Discount")
plt.xlabel("Price")
plt.legend()
plt.xlim(0, 20000)
plt.tight_layout()
save_plot(fig2, 'Price_distribution.png')
plt.show()

# ------------------------------------------------------------------------------
# 14. Visualization: Rating Distribution
# ------------------------------------------------------------------------------
fig3 = plt.figure(figsize=(8, 5))
sns.histplot(df['rating'].dropna(), bins=20, kde=True, color='purple')
plt.title("Distribution of Ratings")
plt.xlabel("Rating")
plt.ylabel("Frequency")
plt.tight_layout()
save_plot(fig3, 'Rating_distribution.png')
plt.show()

# ------------------------------------------------------------------------------
# 15. Visualization: Correlation Heatmap
# ------------------------------------------------------------------------------
fig4 = plt.figure(figsize=(8, 6))
corr = df[['actual_price', 'discounted_price', 'discount_percentage', 'rating', 'rating_count']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.tight_layout()
save_plot(fig4, 'Correlation_heatmap.png')
plt.show()

# ------------------------------------------------------------------------------
# 16. Visualization: Discount % vs Rating
# ------------------------------------------------------------------------------
fig5 = plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='discount_percentage', y='rating', alpha=0.5)
plt.title("Discount % vs Product Rating")
plt.xlabel("Discount Percentage")
plt.ylabel("Rating")
plt.tight_layout()
save_plot(fig5, 'Discount_vs_Rating.png')
plt.show()

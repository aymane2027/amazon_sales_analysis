# ------------------------------------------------------------------------------
# 0. Imports
# ------------------------------------------------------------------------------
import pandas as pd
import matplotlib.pylab as plt
from wordcloud import WordCloud, STOPWORDS
from functions import save_plot

# ------------------------------------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------------------------------------
file_path = r"C:\Users\hp\.cache\kagglehub\datasets\karkavelrajaj\amazon-sales-dataset\versions\1\amazon.csv"
df = pd.read_csv(file_path)

# ------------------------------------------------------------------------------
# 2. Preprocess Review Content
# ------------------------------------------------------------------------------

# Drop rows with missing reviews
df = df.dropna(subset=['review_content'])

# Combine all review content into one large string
text = " ".join(str(review) for review in df['review_content']).lower()

# Define stopwords (can be extended with domain-specific terms)
stop_words = set(STOPWORDS)

# ------------------------------------------------------------------------------
# 3. Generate Word Cloud
# ------------------------------------------------------------------------------
wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color='white',
    stopwords=stop_words,
    colormap='viridis'
).generate(text)

# ------------------------------------------------------------------------------
# 4. Plot and Save Word Cloud
# ------------------------------------------------------------------------------
fig1 = plt.figure(figsize=(15, 7))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title("Word Cloud of Product Reviews", fontsize=20)
plt.tight_layout()
save_plot(fig1, 'Word_Cloud_of_Product_Reviews.png')
plt.show()

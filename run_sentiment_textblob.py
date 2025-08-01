import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from collections import Counter
from wordcloud import STOPWORDS

# ------------------------------------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------------------------------------
file_path = r"C:\Users\hp\.cache\kagglehub\datasets\karkavelrajaj\amazon-sales-dataset\versions\1\amazon.csv"
df = pd.read_csv(file_path)

# ------------------------------------------------------------------------------
# 2. Combine All Review Text
# ------------------------------------------------------------------------------
text = " ".join(str(review) for review in df['review_content'])

# ------------------------------------------------------------------------------
# 3. Sentiment Analysis using TextBlob
# ------------------------------------------------------------------------------

def get_sentiment(text):
    if isinstance(text, str):
        blob = TextBlob(text)
        return blob.sentiment.polarity, blob.sentiment.subjectivity
    return None, None

# Apply sentiment analysis to each review
df[['polarity', 'subjectivity']] = df['review_content'].apply(
    lambda x: pd.Series(get_sentiment(x))
)

# Label sentiment based on polarity
def get_sentiment_label(score):
    if score > 0:
        return 'positive'
    elif score < 0:
        return 'negative'
    else:
        return 'neutral'

df['sentiment'] = df['polarity'].apply(get_sentiment_label)

# Preview result
print(df[['review_content', 'polarity', 'subjectivity']].head(10))

# ------------------------------------------------------------------------------
# 4. Visualize Polarity and Subjectivity Distributions
# ------------------------------------------------------------------------------
plt.figure(figsize=(10, 5))
sns.histplot(df['polarity'], bins=30, kde=True, color='skyblue')
plt.title('Polarity Distribution')
plt.xlabel('Polarity')
plt.ylabel('Frequency')
plt.show()

plt.figure(figsize=(10, 5))
sns.histplot(df['subjectivity'], bins=30, kde=True, color='salmon')
plt.title('Subjectivity Distribution')
plt.xlabel('Subjectivity')
plt.ylabel('Frequency')
plt.show()

# ------------------------------------------------------------------------------
# 5. Most Common Words in Reviews
# ------------------------------------------------------------------------------

# Tokenize words, convert to lowercase, and remove stopwords
words = text.lower().split()
filtered_words = [word for word in words if word not in STOPWORDS]

# Count word frequencies
word_freq = Counter(filtered_words)
common_words = word_freq.most_common(20)

# Convert to DataFrame for visualization
word_df = pd.DataFrame(common_words, columns=['word', 'count'])

# Plot top 20 words
plt.figure(figsize=(12, 6))
sns.barplot(data=word_df, x='count', y='word', palette='viridis')
plt.title("Top 20 Most Common Words in Reviews")
plt.xlabel("Count")
plt.ylabel("Words")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------------------
# 6. Sentiment Distribution Visualization
# ------------------------------------------------------------------------------

# Bar plot for sentiment counts
sentiment_counts = df['sentiment'].value_counts()
plt.figure(figsize=(6, 4))
sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, palette="Set2")
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.show()

# Boxplot: Subjectivity per Sentiment
plt.figure(figsize=(7, 5))
sns.boxplot(x='sentiment', y='subjectivity', data=df, palette="coolwarm")
plt.title("Subjectivity per Sentiment Category")
plt.xlabel("Sentiment")
plt.ylabel("Subjectivity")
plt.show()

# Pie chart for sentiment proportion
plt.figure(figsize=(6, 6))
plt.pie(
    sentiment_counts,
    labels=sentiment_counts.index,
    autopct='%1.1f%%',
    startangle=90,
    colors=sns.color_palette('Set2')
)
plt.title("Sentiment Proportion")
plt.axis('equal')
plt.show()

# ------------------------------------------------------------------------------
# 7. Positive Review Percentage
# ------------------------------------------------------------------------------
positive_ratio = (df['sentiment'] == 'positive').mean()
print(f"Percentage of positive reviews: {positive_ratio * 100:.2f}%")

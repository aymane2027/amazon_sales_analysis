


```markdown
# 🛍️ Amazon Product Analysis & Recommender System

This project provides an end-to-end data analysis pipeline on Amazon product listings. It includes **exploratory data analysis (EDA)**, **text sentiment analysis**, **recommendation engine**, and an interactive **Streamlit dashboard**. The main goal is to understand customer preferences, identify best-selling brands, and build tools that help users discover high-rated products.

---

## 📊 Features

- 📁 Load and clean Amazon product data.

- 📈 Analyze top brands, categories, and review patterns.

- 🌐 Word clouds for  reviews.

- 🤖 Sentiment analysis using TextBlob.

- 🔍 TF-IDF–based content-based recommender system.

- 💡 Streamlit web app for interactive exploration.

```
## 🗂️ Project Structure

```bash
📁 amazon/
├── amazon.csv                      # Dataset
├── deploy_streamlit_app.py        # Main Streamlit app
├── EDA_amazon_sales.py            # Exploratory Data Analysis (EDA)

├── functions.py                   # Utility functions used across modules
├── recomendation_system.py        # Product Recommendation System
├── requirements.txt               # Project dependencies
├── run_sentiment_textblob.py      # Sentiment Analysis using TextBlob
├── word_cloud_reviews.py          # Word Cloud Generator for reviews
│
└── plots/                         # Pre-generated plots and visualizations
    ├── avg_rating.png
    ├── top5_brands.png
    ├── top_categories.png
    ├── wordcloud_positive_reviews.png
    └── wordcloud_negative_reviews.png

```
## 🚀 How to Run Locally

1. **Clone the repository**

```bash
git clone https://github.com/your-username/amazon-analysis.git
cd amazon
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

3. **Run Streamlit app**

```bash
streamlit run deploy_steamlit_app.py
```

---

## 🖼️ Sample Visualizations

### 📌 Top 10 categories 

![Top 10 categories](plots/Top_10_categories.png)

### 🛍️ Price distribution

![Price distribution](plots/Price_distribution.png)

### ⭐  Ratings Distribution

![Ratings Distribution](plots/Rating_distribution.png)

### 💬 Word Cloud

![Word Cloud ](plots/Word_Cloud_of_Product_Reviews.png)

### Correlation heatmap

![Correlation heatmap](plots/Correlation_heatmap.png)

## 📦 Requirements

All the necessary Python libraries for this project are listed in the `requirements.txt` file.  
To set up the environment and install all required packages, simply run the following command in your terminal:

```bash
pip install -r requirements.txt
```

### Main Libraries Used:
- `pandas` – for data manipulation
- `matplotlib` and `seaborn` – for data visualization
- `plotly` – for interactive charts
- `streamlit` – to build the web application
- `scikit-learn` – for recommendation system (e.g., TF-IDF & cosine similarity)
- `textblob` – for sentiment analysis
- `wordcloud` – to generate visual representations of text data


## 👨‍💻 Author

> Built with ❤️ by **Aymane**
> Feel free to connect on [LinkedIn](www.linkedin.com/in/aymane-zouni-a49595362) or share feedback!

---



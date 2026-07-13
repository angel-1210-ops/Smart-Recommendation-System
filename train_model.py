import pandas as pd
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data = pd.read_csv("data/movies.csv")

vectorizer = CountVectorizer()
genre_matrix = vectorizer.fit_transform(data["Genre"])

similarity = cosine_similarity(genre_matrix)

joblib.dump((data, similarity), "models/recommendation_model.pkl")

print("✅ Recommendation Model Created!")
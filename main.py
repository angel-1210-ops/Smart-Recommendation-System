import pandas as pd
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_FILE = "data/movies.csv"
MODEL_FILE = "models/recommendation_model.pkl"


def train_model():
    data = pd.read_csv(DATA_FILE)

    vectorizer = CountVectorizer()
    genre_matrix = vectorizer.fit_transform(data["Genre"])

    similarity = cosine_similarity(genre_matrix)

    joblib.dump((data, similarity), MODEL_FILE)


def view_movies():
    data = pd.read_csv(DATA_FILE)
    print("\n========== Movie List ==========")
    print(data.to_string(index=False))


def recommend_movie():
    data, similarity = joblib.load(MODEL_FILE)

    movie = input("Enter Movie Name: ")

    if movie not in data["Movie"].values:
        print("❌ Movie not found!")
        return

    index = data[data["Movie"] == movie].index[0]

    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\n🎬 Recommended Movies:")

    count = 0
    for i, score in scores:
        if data.iloc[i]["Movie"] != movie:
            print("-", data.iloc[i]["Movie"])
            count += 1

        if count == 5:
            break


def add_movie():
    movie = input("Movie Name: ")
    genre = input("Genre: ")

    new_row = pd.DataFrame({
        "Movie": [movie],
        "Genre": [genre]
    })

    new_row.to_csv(DATA_FILE, mode="a", header=False, index=False)

    train_model()

    print("✅ Movie Added Successfully!")


def delete_movie():
    data = pd.read_csv(DATA_FILE)

    movie = input("Movie Name to Delete: ")

    if movie in data["Movie"].values:

        data = data[data["Movie"] != movie]

        data.to_csv(DATA_FILE, index=False)

        train_model()

        print("✅ Movie Deleted!")

    else:
        print("Movie not found!")


while True:

    print("\n==============================")
    print(" SMART RECOMMENDATION SYSTEM")
    print("==============================")
    print("1. View Movies")
    print("2. Recommend Movies")
    print("3. Add Movie")
    print("4. Delete Movie")
    print("5. Exit")

    choice = input("Enter Choice: ")

    if choice == "1":
        view_movies()

    elif choice == "2":
        recommend_movie()

    elif choice == "3":
        add_movie()

    elif choice == "4":
        delete_movie()

    elif choice == "5":
        print("Thank You!")
        break

    else:
        print("Invalid Choice!")
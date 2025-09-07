from flask import Flask, request, jsonify
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from flask_cors import CORS  # allow frontend access

app = Flask(__name__)
CORS(app)

# Load dataset
movies_data = pd.read_csv("movies.csv", encoding="utf-8")

# Debug: check columns available
print("✅ Columns in dataset:", movies_data.columns.tolist())
print("✅ Total movies loaded:", len(movies_data))

# Select only existing features from dataset
selected_features = ['genres', 'keywords', 'tagline', 'overview']

# Fill missing values
for feature in selected_features:
    if feature in movies_data.columns and movies_data[feature].dtype == 'O':
        movies_data[feature] = movies_data[feature].fillna('')
    else:
        print(f"⚠️ Skipping {feature}, not found in dataset")

# Combine features
movies_data['combined_features'] = (
    movies_data['genres'].astype(str) + " " +
    movies_data['keywords'].astype(str) + " " +
    movies_data['tagline'].astype(str) + " " +
    movies_data['overview'].astype(str)
)

# Vectorize
vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(movies_data['combined_features'])
similarity = cosine_similarity(feature_vectors)


def recommend(movie_name):
    # check if title column exists
    if 'title' not in movies_data.columns:
        return {"error": "No 'title' column found in dataset."}

    list_of_all_titles = movies_data['title'].tolist()
    find_close_match = difflib.get_close_matches(movie_name, list_of_all_titles)

    if not find_close_match:
        return {"error": f"No close match found for '{movie_name}'."}

    close_match = find_close_match[0]
    index_of_the_movie = movies_data[movies_data.title == close_match].index[0]

    similarity_score = list(enumerate(similarity[index_of_the_movie]))
    sorted_similar_movies = sorted(similarity_score, key=lambda x: x[1], reverse=True)

    recommendations = []
    for i, movie in enumerate(sorted_similar_movies[:10]):  # top 10
        movie_title = movies_data.iloc[movie[0]]['title']
        score = round(movie[1] * 100, 2)  # similarity in %
        recommendations.append({"title": movie_title, "similarity": score})

    return {
        "input_movie": close_match,
        "recommendations": recommendations
    }


@app.route("/recommend", methods=["POST"])
def get_recommendations():
    data = request.json
    movie_name = data.get("movie_name", "")
    result = recommend(movie_name)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)

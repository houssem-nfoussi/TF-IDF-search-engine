from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
import os

app = Flask(__name__)

# Load the 3 filtered paragraphs
def load_paragraphs():
    paras = []
    for i in range(1, 4):
        path = f"paragfiltr{i}.txt"
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                paras.append(f.read())
        else:
            paras.append("")
    return paras

paragraphs = load_paragraphs()
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(paragraphs)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    query = request.form.get('query', '')
    if not query.strip():
        return jsonify({"error": "Veuillez entrer un mot ou une phrase."})

    query_vec = vectorizer.transform([query])
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

    best_index = int(similarities.argmax())   # convert NumPy int64 to Python int
    best_paragraph = paragraphs[best_index]
    score = float(similarities[best_index])   # convert NumPy float64 to Python float


    return jsonify({
        "best_index": best_index + 1,
        "score": round(float(score), 3),
        "paragraph": best_paragraph
    })

if __name__ == '__main__':
    app.run(debug=True)

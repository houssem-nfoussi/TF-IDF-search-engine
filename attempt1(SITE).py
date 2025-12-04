import re
import math
import nltk
import spacy
from nltk.corpus import stopwords

# Download stopwords (only first time)
nltk.download("stopwords")

# Load French spaCy model
nlp = spacy.load("fr_core_news_sm")

# --- Load paragraphs ---
files = ["paragraphe1.txt", "paragraphe2.txt", "paragraphe3.txt"]
paragraphs = []

for file in files:
    try:
        with open(file, "r", encoding="utf-8") as f:
            paragraphs.append(f.read())
    except:
        paragraphs.append("")

# --- Preprocessing ---
def preprocess(text):
    text = text.lower().replace("’", "'")
    elision_patterns = {
        r"\bd['’](?=[a-z])": "de ",
        r"\bl['’](?=[a-z])": "le ",
        r"\bj['’](?=[a-z])": "je ",
        r"\bs['’](?=[a-z])": "se ",
        r"\bn['’](?=[a-z])": "ne ",
        r"\bm['’](?=[a-z])": "me ",
        r"\bt['’](?=[a-z])": "te ",
        r"\bc['’](?=[a-z])": "ce ",
        r"\bqu['’](?=[a-z])": "que ",
    }
    for pattern, repl in elision_patterns.items():
        text = re.sub(pattern, repl, text)

    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()

    stop_words = set(stopwords.words("french"))
    tokens = [w for w in tokens if w.isalpha() and w not in stop_words]

    doc = nlp(" ".join(tokens))
    return [token.lemma_.lower() for token in doc if len(token.lemma_) > 1]

# Preprocess paragraphs
docs = [preprocess(p) for p in paragraphs]

# --- Compute IDF ---
nb_docs = len(docs)
all_words = set(w for doc in docs for w in doc)

idf_scores = {}
for word in all_words:
    count = sum(1 for doc in docs if word in doc)
    idf_scores[word] = math.log(nb_docs / (1 + count)) + 1

# --- Compute TF-IDF ---
tfidf_docs = []
for doc in docs:
    total = len(doc)
    tf = {w: doc.count(w) / total for w in doc} if total > 0 else {}
    tfidf = {w: tf[w] * idf_scores[w] for w in tf}
    tfidf_sorted = dict(sorted(tfidf.items(), key=lambda x: x[1], reverse=True))
    tfidf_docs.append(tfidf_sorted)

# --- Search for a word ---
def search_word(query):
    query = query.lower().strip()
    found_scores = []

    for i, tfidf in enumerate(tfidf_docs):
        if query in tfidf:
            found_scores.append((i + 1, tfidf[query]))

    result = {"query": query, "found": found_scores}

    if found_scores:
        best_para = max(found_scores, key=lambda x: x[1])
        result["best"] = {
            "paragraph": best_para[0],
            "score": best_para[1],
            "text": paragraphs[best_para[0] - 1]
        }

    return result

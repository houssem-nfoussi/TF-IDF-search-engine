import re
import math
import nltk
import spacy
from nltk.corpus import stopwords
import json
import tkinter as tk
from tkinter import scrolledtext, messagebox

# --- Setup NLP ---
nltk.download("stopwords")
nlp = spacy.load("fr_core_news_sm")

# --- Step 1: Read input files ---
files = ["paragraphe1.txt", "paragraphe2.txt", "paragraphe3.txt"]
paragraphs = []

for file in files:
    try:
        with open(file, "r", encoding="utf-8") as f:
            paragraphs.append(f.read())
    except FileNotFoundError:
        paragraphs.append("")

# --- Step 2: Preprocessing ---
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

# --- Step 3: Preprocess and save filtered files ---
docs = []
for i, parag in enumerate(paragraphs):
    filtred = preprocess(parag)
    docs.append(filtred)
    with open(f"paragfiltr{i+1}.txt", "w", encoding="utf-8") as f:
        f.write(" ".join(filtred))

# --- Step 4: Compute global IDF ---
nb_docs = len(docs)
all_words = set(word for doc in docs for word in doc)
idf_scores = {}
for word in all_words:
    count = sum(1 for doc in docs if word in doc)
    idf_scores[word] = math.log(nb_docs / (1 + count)) + 1

# --- Step 5: Compute TF-IDF for each paragraph ---
tfidf_docs = []
for doc in docs:
    total = len(doc)
    tf = {w: doc.count(w)/total for w in doc} if total > 0 else {}
    tfidf = {w: tf[w]*idf_scores[w] for w in tf}
    tfidf_sorted = dict(sorted(tfidf.items(), key=lambda x: x[1], reverse=True))
    tfidf_docs.append(tfidf_sorted)

with open("tfidf_docs.json", "w", encoding="utf-8") as f:
    json.dump(tfidf_docs, f, ensure_ascii=False, indent=4)

# --- Step 6: Create GUI ---
root = tk.Tk()
root.title("Recherche TF-IDF")
root.geometry("600x500")
root.config(bg="#f5f5f5")

# Title
title_label = tk.Label(root, text="🔍 Recherche de mots avec TF-IDF", font=("Arial", 16, "bold"), bg="#f5f5f5")
title_label.pack(pady=10)

# Input frame
frame = tk.Frame(root, bg="#f5f5f5")
frame.pack(pady=10)

entry_label = tk.Label(frame, text="Entrez un mot :", font=("Arial", 12), bg="#f5f5f5")
entry_label.grid(row=0, column=0, padx=5)
entry = tk.Entry(frame, font=("Arial", 12), width=25)
entry.grid(row=0, column=1, padx=5)

# Output area
output_box = scrolledtext.ScrolledText(root, width=70, height=20, font=("Consolas", 10))
output_box.pack(pady=10)

# --- Search function ---
def search_word():
    query = entry.get().lower().strip()
    output_box.delete(1.0, tk.END)
    if not query:
        messagebox.showwarning("Attention", "Veuillez entrer un mot à rechercher.")
        return
    
    found_scores = []
    for i, tfidf in enumerate(tfidf_docs):
        if query in tfidf:
            found_scores.append((i + 1, tfidf[query]))  # (numéro paragraphe, score)

    if not found_scores:
        output_box.insert(tk.END, f"❌ Le mot '{query}' n'existe dans aucun paragraphe.\n")
    else:
        output_box.insert(tk.END, f"✅ Le mot '{query}' a été trouvé dans {len(found_scores)} paragraphe(s):\n\n")
        for idx, score in found_scores:
            output_box.insert(tk.END, f"   - Paragraphe {idx} → TF-IDF = {score:.4f}\n")
        best_para = max(found_scores, key=lambda x: x[1])
        output_box.insert(tk.END, f"\n🏆 Paragraphe le plus pertinent : {best_para[0]} (score = {best_para[1]:.4f})\n")
        output_box.insert(tk.END, f"\n--- Texte du paragraphe {best_para[0]} ---\n")
        output_box.insert(tk.END, paragraphs[best_para[0]-1])

# Button
search_btn = tk.Button(root, text="Rechercher", font=("Arial", 12, "bold"), bg="#4CAF50", fg="white", command=search_word)
search_btn.pack(pady=5)

root.mainloop()

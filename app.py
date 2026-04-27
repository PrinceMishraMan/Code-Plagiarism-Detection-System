from flask import Flask, request, jsonify, render_template
import os
import joblib
import re
from Levenshtein import distance as levenshtein_distance
from sklearn.feature_extraction.text import TfidfVectorizer

app = Flask(__name__)
model = joblib.load("plagiarism_model.joblib")

def read_file(file_storage):
    try:
        return file_storage.read().decode('utf-8')
    except:
        return ""

def tokenize(code):
    code = re.sub(r'//.*?\n|/\*.*?\*/', '', code, flags=re.S)
    code = re.sub(r'\W+', ' ', code)
    return code.lower().split()

def cosine_similarity(a, b):
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform([a, b])
    return (tfidf * tfidf.T).toarray()[0, 1]

def jaccard_similarity(tokens1, tokens2):
    set1, set2 = set(tokens1), set(tokens2)
    return len(set1 & set2) / len(set1 | set2) if set1 | set2 else 0

def normalized_levenshtein(a, b):
    if not a and not b:
        return 1
    dist = levenshtein_distance(a, b)
    return 1 - dist / max(len(a), len(b))

def token_count_ratio(tokens1, tokens2):
    return len(tokens1) / len(tokens2) if len(tokens2) != 0 else 0

def exact_line_match(lines1, lines2):
    lines1, lines2 = set(lines1), set(lines2)
    if not lines1 or not lines2:
        return 0
    return len(lines1 & lines2) / len(lines1 | lines2)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if 'file1' not in request.files or 'file2' not in request.files:
            return render_template("index.html", error="Please upload both files.")

        code1 = read_file(request.files['file1'])
        code2 = read_file(request.files['file2'])

        tokens1 = tokenize(code1)
        tokens2 = tokenize(code2)

        features = [
            cosine_similarity(code1, code2),
            jaccard_similarity(tokens1, tokens2),
            normalized_levenshtein(code1, code2),
            token_count_ratio(tokens1, tokens2),
            exact_line_match(code1.splitlines(), code2.splitlines())
        ]

        prediction = model.predict([features])[0]
        prob = model.predict_proba([features])[0][1]

        return render_template("index.html", result={
            "prediction": "Plagiarized" if prediction else "Not Plagiarized",
            "confidence": round(prob * 100, 2),
            "features": {
                "Cosine Similarity": round(features[0], 3),
                "Jaccard Similarity": round(features[1], 3),
                "Levenshtein Ratio": round(features[2], 3),
                "Token Count Ratio": round(features[3], 3),
                "Exact Line Match %": round(features[4]*100, 2)
            }
        })

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)

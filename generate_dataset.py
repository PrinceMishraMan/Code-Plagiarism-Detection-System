import os
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import jaccard_score
from difflib import SequenceMatcher
from Levenshtein import distance as levenshtein_distance

def read_file(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    except:
        return ''

def tokenize(code):
    code = re.sub(r'//.*?\n|/\*.*?\*/', '', code, flags=re.S)  # remove comments
    code = re.sub(r'\W+', ' ', code)  # remove non-alphanum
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

def extract_features(file1, file2):
    code1 = read_file(file1)
    code2 = read_file(file2)

    tokens1 = tokenize(code1)
    tokens2 = tokenize(code2)

    lines1 = code1.splitlines()
    lines2 = code2.splitlines()

    return {
        "file1": file1,
        "file2": file2,
        "cosine_sim": cosine_similarity(code1, code2),
        "jaccard_sim": jaccard_similarity(tokens1, tokens2),
        "levenshtein_ratio": normalized_levenshtein(code1, code2),
        "token_count_ratio": token_count_ratio(tokens1, tokens2),
        "exact_line_match_pct": exact_line_match(lines1, lines2)
    }

import glob

def build_dataset(base_dir="Dataset"):
    data = []

    for problem in os.listdir(base_dir):
        problem_path = os.path.join(base_dir, problem)
        if not os.path.isdir(problem_path):
            continue

        original_dir = os.path.join(problem_path, "original")
        plag_dir = os.path.join(problem_path, "plagiarized")
        nonplag_dir = os.path.join(problem_path, "non-plagiarized")

        if not all(os.path.exists(d) for d in [original_dir, plag_dir, nonplag_dir]):
            print(f"❌ Skipping {problem}: one or more folders missing.")
            continue

        original_files = [os.path.join(original_dir, f) for f in os.listdir(original_dir) if f.endswith(".java")]
        plag_files = glob.glob(os.path.join(plag_dir, '**', '*.java'), recursive=True)
        nonplag_files = glob.glob(os.path.join(nonplag_dir, '**', '*.java'), recursive=True)

        if not original_files or not plag_files or not nonplag_files:
            print(f"⚠️ No valid .java files in {problem}. Skipping...")
            continue

        for orig in original_files:
            for plag in plag_files:
                features = extract_features(orig, plag)
                features['label'] = 1
                data.append(features)

            for nonplag in nonplag_files:
                features = extract_features(orig, nonplag)
                features['label'] = 0
                data.append(features)

        print(f"✅ Processed {problem}: {len(original_files)} originals × ({len(plag_files)} plag + {len(nonplag_files)} non-plag)")

    return pd.DataFrame(data)


if __name__ == "__main__":
    df = build_dataset("C:\\Users\\princ\\Downloads\\MOSS\\IR-Plag-Dataset")
    df.to_csv("plagiarism_features.csv", index=False)
    print("✅ Feature extraction complete. Saved to plagiarism_features.csv")

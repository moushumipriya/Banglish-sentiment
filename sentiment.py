"""Sentiment classification of Banglish (romanised Bangla) sentences."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


def build(analyzer, ngrams, clf):
    return make_pipeline(TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams), clf)


MODELS = {
    "word unigrams + naive Bayes": build("word", (1, 1), MultinomialNB()),
    "word 1-2 grams + logistic regression": build("word", (1, 2), LogisticRegression(C=5)),
    "char 2-5 grams + logistic regression": build("char_wb", (2, 5), LogisticRegression(C=5)),
}


def main():
    df = pd.read_csv("data.csv")
    # sentences i and i+30 share a topic with opposite labels: keep each pair in one fold
    pairs = df.index % (len(df) // 2)
    folds = [StratifiedGroupKFold(5, shuffle=True, random_state=r) for r in range(10)]
    lines = ["| model | accuracy (mean ± std) |", "|---|---|"]
    for name, model in MODELS.items():
        s = np.concatenate([cross_val_score(model, df.text, df.label, groups=pairs, cv=cv)
                            for cv in folds])
        lines.append(f"| {name} | {s.mean():.2f} ± {s.std():.2f} |")
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if len(sys.argv) > 1:
        model = MODELS["char 2-5 grams + logistic regression"].fit(df.text, df.label)
        text = " ".join(sys.argv[1:])
        print(text, "->", model.predict([text])[0])


if __name__ == "__main__":
    main()

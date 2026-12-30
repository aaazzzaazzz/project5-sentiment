"""Linear kernels for TF-IDF, sentiment lexicon and frozen image features."""
import html
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def clean(text):
    text = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", html.unescape(text))
    return " ".join(text.replace("#", " ").split())


def text_kernels(train, query):
    # Row order in every kernel: fitting examples first, query examples last.
    n = len(train)
    docs = [clean(t) for t in (*train, *query)]

    def gram(corpus, **kwargs):
        encoder = TfidfVectorizer(sublinear_tf=True, strip_accents="unicode", **kwargs)
        encoder.fit(corpus[:n])
        x = encoder.transform(corpus)
        return (x @ x[:n].T).toarray()

    word = gram(docs, ngram_range=(1, 2))
    char = gram(docs, analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    mixed = 0.5 * (word + char)
    del char
    analyzer = SentimentIntensityAnalyzer()
    scores = [analyzer.polarity_scores(t) for t in docs]
    lex = np.array([[s["pos"], s["neg"], s["compound"]] for s in scores])
    return {"word": word, "mixed": mixed, "lexicon": mixed + 0.1 * (lex @ lex[:n].T)}


def image_kernel(features, train, query):
    x = features[np.r_[train, query]].astype(np.float64)
    x = normalize(x - x[:len(train)].mean(axis=0))
    return x @ x[:len(train)].T

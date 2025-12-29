from sklearn.feature_extraction.text import TfidfVectorizer

def tfidf_vectorizer(max_features=5000, ngram=(1,1)):
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram
    )
"""Score text with a stored hashed TF-IDF linear head."""
import argparse
from pathlib import Path
try:
    from .runtime import initialize
except ImportError:
    from runtime import initialize
initialize()
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer


def score(head, texts):
    vectorizer = HashingVectorizer(n_features=int(head['n_features']),
                                  ngram_range=tuple(head['ngram_range']), alternate_sign=False, norm=None)
    transform = TfidfTransformer(sublinear_tf=bool(head['sublinear_tf']), norm=str(head['norm']))
    transform.idf_ = head['idf']
    x = transform.transform(vectorizer.transform(texts))
    return np.asarray(x @ head['coef'].reshape(-1)).reshape(-1) + head['intercept'].reshape(-1)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('head', type=Path)
    parser.add_argument('rows', type=Path)
    parser.add_argument('--text-column', default='text')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    texts = pd.read_parquet(args.rows, columns=[args.text_column])[args.text_column].fillna('').tolist()
    with np.load(args.head, allow_pickle=False) as head:
        np.save(args.output, score(head, texts))


if __name__ == '__main__':
    main()

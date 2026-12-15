import numpy as np
from catboost import CatBoostClassifier
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from models.features import cos_sparse

FEATS = ['als', 'ppr', 'r_als', 'r_ppr', 'rank', 'co_like', 'co_rate', 'title_lex', 'pop_a', 'pop_c', 'n_c', 'ctr_c']


def tfidf(texts, mf):
    return TfidfVectorizer(max_features=mf, min_df=2, sublinear_tf=True).fit_transform(texts).tocsr()


def encode(titles, texts, name, device):
    enc = SentenceTransformer(name, device=device)
    enc.max_seq_length = 128
    s = ['passage: ' + t + '. ' + x[:700] for t, x in zip(titles, texts)]
    return enc.encode(s, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def text_sims(a, c, T, E):
    return cos_sparse(T, a, c), (E[a] * E[c]).sum(1)


def label(lex, emb, lo, hi):
    y = np.full(len(lex), -1)
    y[(lex >= hi[0]) & (emb >= hi[1])] = 1
    y[(lex < lo[0]) & (emb < lo[1])] = 0
    return y


def fit(X, y, seed):
    m = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, random_seed=seed, verbose=0, thread_count=-1)
    m.fit(X, y)
    return m

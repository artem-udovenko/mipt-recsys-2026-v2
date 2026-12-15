import pandas as pd
from catboost import CatBoostClassifier

FEATS = ['als', 'ppr', 'r_als', 'r_ppr', 'rank', 'co_like', 'co_rate', 'title_lex', 'pop_a', 'pop_c', 'n_c', 'ctr_c', 'like_rate', 'rel']


def examples(d, anchors, target):
    out = []
    users = anchors.u.unique()
    for b in range(0, len(users), 1000):
        us = users[b:b + 1000]
        x = anchors[anchors.u.isin(us)].merge(d, on='a')
        t = target[target.u.isin(us)][['u', 'i', 'r']].rename(columns={'i': 'c', 'r': 'y'})
        out.append(x.merge(t, on=['u', 'c']))
    return pd.concat(out, ignore_index=True)


def fit(X, y, seed):
    m = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, random_seed=seed, verbose=0, thread_count=-1)
    m.fit(X, y)
    return m

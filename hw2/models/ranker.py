import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

COLS = ['rel', 'att', 'als', 'ppr', 'like_rate']
FEATS = ['n', 's', 'rank_min', 'pop_c', 'ctr_c', 'n_anchors'] + [k + '_sum' for k in COLS] + [k + '_max' for k in COLS]


def candidates(d, anchors, seen, M, ni, cols):
    out = []
    users = anchors.u.unique()
    na = anchors.groupby('u').size()
    agg = {'n': ('a', 'size'), 's': ('s', 'sum'), 'rank_min': ('rank', 'min'), 'pop_c': ('pop_c', 'first'), 'ctr_c': ('ctr_c', 'first')}
    for k in cols:
        agg[k + '_sum'] = (k, 'sum')
        agg[k + '_max'] = (k, 'max')
    for b in range(0, len(users), 1000):
        us = users[b:b + 1000]
        x = anchors[anchors.u.isin(us)].merge(d, on='a')
        sn = seen[seen.u.isin(us)]
        x = x[~np.isin(x.u.values * ni + x.c.values, sn.u.values * ni + sn.i.values)]
        g = x.groupby(['u', 'c']).agg(**agg).reset_index()
        g = g.sort_values(['u', 's'], ascending=[True, False])
        out.append(g.groupby('u').head(M))
    c = pd.concat(out, ignore_index=True)
    c['n_anchors'] = na[c.u].values
    return c


def fit(X, y, Xv, yv, seed):
    m = CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.05, random_seed=seed, verbose=0,
                           thread_count=-1, eval_metric='AUC', early_stopping_rounds=50)
    m.fit(X, y, eval_set=(Xv, yv))
    return m

import csv
import gzip
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

csv.field_size_limit(10**9)


def load_ratings(path, frac, min_pos, seed):
    rng = np.random.default_rng(seed)
    rows = []
    n = {'users': 0, 'train': 0, 'test': 0}
    items = set()
    with gzip.open(path, 'rt') as f:
        r = csv.reader(f)
        next(r)
        for x in r:
            tr = json.loads(x[2].replace("'", '"'))
            te = json.loads(x[3].replace("'", '"'))
            n['users'] += 1
            n['train'] += len(tr)
            n['test'] += len(te)
            items.update(tr)
            items.update(te)
            if sum(tr.values()) < min_pos or rng.random() > frac:
                continue
            u = int(x[1])
            for i, v in tr.items():
                rows.append((u, int(i), v, 0))
            for i, v in te.items():
                rows.append((u, int(i), v, 1))
    n['items'] = len(items)
    df = pd.DataFrame(rows, columns=['user', 'item', 'r', 'test'])
    return df, n


def prepare(df, min_cnt, shares, seed):
    cnt = df[df.test == 0].item.value_counts()
    items = np.sort(cnt.index[cnt >= min_cnt].values)
    users = np.sort(df.user.unique())
    df = df.copy()
    df['u'] = np.searchsorted(users, df.user)
    df['i'] = np.searchsorted(items, df.item)
    df.loc[~df.item.isin(items), 'i'] = -1
    tr = df[(df.test == 0) & (df.i >= 0)].copy()
    te = df[df.test == 1].copy()
    rng = np.random.default_rng(seed)
    tr['q'] = rng.random(len(tr))
    tr['q'] = tr.groupby('u').q.rank(pct=True)
    tr['part'] = 'v'
    tr.loc[tr.q <= shares[0] + shares[1], 'part'] = 'a'
    tr.loc[tr.q <= shares[0], 'part'] = 'h'
    return tr.drop(columns='q'), te, users, items


def matrix(d, nu, ni, likes):
    if likes:
        d = d[d.r == 1]
    return sp.csr_matrix((np.ones(len(d), dtype=np.float32), (d.u.values, d.i.values)), shape=(nu, ni))


def targets(t, seen, ni):
    t = t[(t.r == 1) & (t.i >= 0)]
    t = t[~np.isin(t.u.values * ni + t.i.values, seen.u.values * ni + seen.i.values)]
    return t.groupby('u').i.apply(set).to_dict()


def load_meta(path, items):
    s = set(items.tolist())
    t = {}
    with gzip.open(path, 'rt') as f:
        r = csv.reader(f)
        next(r)
        for x in r:
            if int(x[1]) in s:
                t[int(x[1])] = (x[2], x[3])
    titles = [t[i][0] for i in items]
    texts = [t[i][1] for i in items]
    return titles, texts

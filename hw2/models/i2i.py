import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.cpu.als import AlternatingLeastSquares


def topk(S, k):
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    s = np.take_along_axis(S, idx, 1)
    o = np.argsort(-s, axis=1)
    return np.take_along_axis(idx, o, 1), np.take_along_axis(s, o, 1)


def als_lists(X, k, f, lam, alpha, it, seed):
    m = AlternatingLeastSquares(factors=f, regularization=lam, alpha=alpha, iterations=it, random_state=seed)
    m.fit(X, show_progress=False)
    V = np.array(m.item_factors)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    I, S = [], []
    for b in range(0, len(V), 2000):
        s = V[b:b + 2000] @ V.T
        s[np.arange(len(s)), np.arange(b, b + len(s))] = -1
        i, sc = topk(s, k)
        I.append(i)
        S.append(sc)
    return np.vstack(I), np.vstack(S), V


def ppr_lists(X, k, a, it, beta):
    du = np.asarray(X.sum(1)).ravel()
    di = np.asarray(X.sum(0)).ravel()
    Mu = (X @ sp.diags(1 / np.maximum(di, 1))).tocsr()
    Mi = (X.T @ sp.diags(1 / np.maximum(du, 1))).tocsr()
    n = X.shape[1]
    w = 1 / np.maximum(di, 1) ** beta
    I, S = [], []
    for b in range(0, n, 2000):
        m = min(2000, n - b)
        e = np.zeros((n, m), dtype=np.float32)
        e[np.arange(b, b + m), np.arange(m)] = 1
        x = e.copy()
        for t in range(it):
            x = (1 - a) * e + a * (Mi @ (Mu @ x))
        s = (x * w[:, None]).T
        s[np.arange(m), np.arange(b, b + m)] = -1
        s[:, di == 0] = -1
        i, sc = topk(s, k)
        I.append(i)
        S.append(sc)
    return np.vstack(I), np.vstack(S)


def merge(Ia, Ip, Sp, V, k):
    n, m = Ia.shape
    a = np.repeat(np.arange(n), m)
    r = np.tile(np.arange(m), n)
    d1 = pd.DataFrame({'a': a, 'c': Ia.ravel(), 'r_als': r})
    d2 = pd.DataFrame({'a': a, 'c': Ip.ravel(), 'r_ppr': r, 'ppr': Sp.ravel()})
    d = d1.merge(d2, on=['a', 'c'], how='outer')
    d['r_als'] = d.r_als.fillna(m)
    d['r_ppr'] = d.r_ppr.fillna(m)
    d['ppr'] = d.ppr.fillna(0)
    d['als'] = (V[d.a.values] * V[d.c.values]).sum(1)
    d['s'] = 1 / (d.r_als + 1) + 1 / (d.r_ppr + 1)
    d = d.sort_values(['a', 's'], ascending=[True, False])
    d['rank'] = d.groupby('a').cumcount()
    return d[d['rank'] < k].reset_index(drop=True)

import numpy as np


def item_stats(Xp, Xr, m):
    pos = np.asarray(Xp.sum(0)).ravel()
    n = np.asarray(Xr.sum(0)).ravel()
    p0 = pos.sum() / n.sum()
    ctr = (pos + m * p0) / (n + m)
    return pos, n, ctr


def co_counts(d, Xp, Xr):
    A = Xp.T.tocsr()
    a = d.a.values
    c = d.c.values
    cl = np.zeros(len(d), dtype=np.float32)
    cr = np.zeros(len(d), dtype=np.float32)
    for b in range(0, A.shape[0], 1000):
        m = (a >= b) & (a < b + 1000)
        L = (A[b:b + 1000] @ Xp).toarray()
        R = (A[b:b + 1000] @ Xr).toarray()
        cl[m] = L[a[m] - b, c[m]]
        cr[m] = R[a[m] - b, c[m]]
    return cl, cr


def cos_sparse(T, a, c):
    s = np.zeros(len(a), dtype=np.float32)
    for b in range(0, len(a), 100000):
        x = T[a[b:b + 100000]].multiply(T[c[b:b + 100000]])
        s[b:b + 100000] = np.asarray(x.sum(1)).ravel()
    return s


def pair_features(d, Xp, Xr, Tt, pos, n, ctr, m):
    d = d.copy()
    d['co_like'], d['co_rate'] = co_counts(d, Xp, Xr)
    d['title_lex'] = cos_sparse(Tt, d.a.values, d.c.values)
    d['pop_a'] = pos[d.a.values]
    d['pop_c'] = pos[d.c.values]
    d['n_c'] = n[d.c.values]
    d['ctr_c'] = ctr[d.c.values]
    d['like_rate'] = (d.co_like + m * d.ctr_c) / (d.co_rate + m)
    return d

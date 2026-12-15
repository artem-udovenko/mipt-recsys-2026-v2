import numpy as np

disc = 1 / np.log2(np.arange(2, 1002))


def ndcg(h, n_rel, k):
    h = np.asarray(h[:k], dtype=float)
    idcg = disc[:min(n_rel, k)].sum()
    return (h * disc[:len(h)]).sum() / idcg if idcg > 0 else 0.0


def top(c, col, k):
    c = c.sort_values(['u', col], ascending=[True, False]).groupby('u').head(k)
    return c.groupby('u').c.apply(list).to_dict()


def evaluate(recs, T, k):
    nd, rc = [], []
    for u, t in T.items():
        r = recs.get(u, [])[:k]
        h = [x in t for x in r]
        nd.append(ndcg(h, len(t), k))
        rc.append(sum(h) / len(t))
    return np.mean(nd), np.mean(rc)


def group_ndcg(x, col, k):
    res = []
    for _, g in x.sort_values(col, ascending=False).groupby(['u', 'a']):
        res.append(ndcg(g.y.values, int(g.y.sum()), k))
    return np.mean(res)

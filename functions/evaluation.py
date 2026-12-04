"""Phase 4: counterfactual revenue of a ranking rule (IPS) and paired bootstrap."""

import numpy as np
import pandas as pd


def ips_by_search(df, rules, seed=42):
    """Estimated gross booking revenue per search for each ranking rule.

    rules: {name: column to sort by (descending), or None for a random order}.
    Each realized booking is re-weighted by theta(new slot) / theta(logged slot), theta_k = k^-beta,
    using the fold's own beta (column 'beta'). Also returns Expedia's realized revenue.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for sid, g in df.groupby("srch_id", sort=False):
        n, beta = len(g), g.beta.iloc[0]
        theta_logged = g.position.to_numpy() ** (-beta)
        booked_rev = (g.booking_bool * g.gross_bookings_usd).to_numpy()
        rec = {"srch_id": sid, "random_bool": g.random_bool.iloc[0], "Expedia (realized)": booked_rev.sum()}
        for name, col in rules.items():
            s = rng.random(n) if col is None else g[col].to_numpy()
            order = np.argsort(-s)
            newpos = np.empty(n)
            newpos[order] = np.arange(1, n + 1)
            rec[name] = ((newpos ** (-beta)) / theta_logged * booked_rev).sum()
        rows.append(rec)
    return pd.DataFrame(rows)


def paired_bootstrap(sub, a, b, B=2000, seed=42):
    """Mean per-search difference a - b with 95% percentile CI, in $ and as % of b."""
    rng = np.random.default_rng(seed)
    d = (sub[a] - sub[b]).to_numpy()
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    base = sub[b].mean()
    lo, hi = np.percentile(m, [2.5, 97.5])
    return pd.Series({"$ / search": d.mean(), "CI low": lo, "CI high": hi,
                      "% uplift": 100 * d.mean() / base, "% CI low": 100 * lo / base, "% CI high": 100 * hi / base})


def within_search_metrics(df, col, label="click_bool", k=5):
    """Ranking quality inside each search (the task is to order hotels within a page).

    Returns the mean over searches of: AUC (searches with both clicked and unclicked hotels),
    NDCG over the whole page, and the share of searches with a clicked hotel in the top k.
    Pooling AUC across searches is avoided: page-share scores are mechanically larger on
    short pages, where each hotel is also more likely to be clicked.
    """
    from sklearn.metrics import roc_auc_score
    aucs, ndcg, topk = [], [], []
    for _, s in df.groupby("srch_id", sort=False):
        y, x = s[label].to_numpy(float), s[col].to_numpy(float)
        if 0 < y.sum() < len(y):
            aucs.append(roc_auc_score(y, x))
        disc = 1 / np.log2(np.arange(2, len(y) + 2))
        ndcg.append((y[np.argsort(-x)] * disc).sum() / (np.sort(y)[::-1] * disc).sum())
        topk.append(y[np.argsort(-x)][:k].max())
    return pd.Series({"within-search AUC": np.mean(aucs), "NDCG": np.mean(ndcg), f"clicked hotel in top {k}": np.mean(topk)})

"""Phases 2-3: click model and booking model."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize

POSITION_TERMS = ["logpos", "logpos_x_normal"]


def fit_conditional_logit(d, cols, raw_cols=(), lam=1e-3):
    """Within-search softmax (conditional logit) fitted by maximum likelihood.

    `cols` are standardized with this data's means/SDs; `raw_cols` (position terms) are not.
    Searches with several clicks use soft labels (each click gets an equal share).
    """
    allc = list(cols) + list(raw_cols)
    X = d[allc].to_numpy(float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    mu[len(cols):], sd[len(cols):] = 0, 1
    Xs = (X - mu) / sd
    y = d.click_bool.to_numpy(float)
    gid = pd.factorize(d.srch_id)[0]
    yt = y / np.bincount(gid, y)[gid]

    def nll(w):
        z = Xs @ w
        zmax = np.full(gid.max() + 1, -np.inf)
        np.maximum.at(zmax, gid, z)
        e = np.exp(z - zmax[gid])
        p = e / np.bincount(gid, e)[gid]
        return -(yt * np.log(p + 1e-300)).sum() + lam * w @ w, Xs.T @ (p - yt) + 2 * lam * w

    w = minimize(nll, np.zeros(len(allc)), jac=True, method="L-BFGS-B").x
    return {"w": w, "mu": mu, "sd": sd, "cols": allc, "n_feat": len(cols)}


def click_propensity(m, d):
    """Position-free attractiveness v = exp(w'x): the position terms are dropped."""
    k = m["n_feat"]
    X = d[m["cols"][:k]].to_numpy(float)
    return np.exp(((X - m["mu"][:k]) / m["sd"][:k]) @ m["w"][:k])


def fit_book(d, features):
    """Logit for P(book | click) on clicked rows, with random_bool as an intercept shift."""
    c = d[d.click_bool == 1]
    return sm.Logit(c.booking_bool, sm.add_constant(c[features + ["random_bool"]])).fit(
        disp=0, method="lbfgs", maxiter=1000)


def book_prob(m, d, features, random_bool=0):
    """Predicted P(book | click); random_bool = 0 is the deployment (non-random display) setting."""
    X = sm.add_constant(d[features].assign(random_bool=random_bool), has_constant="add")[m.params.index]
    return m.predict(X).to_numpy()

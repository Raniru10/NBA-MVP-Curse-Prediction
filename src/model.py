"""
Conditional logit (multinomial choice) model for "which playoff team wins the title".

Within a season s, team i gets a score  u_i = x_i' beta  and
    P(team i is champion | season s) = exp(u_i) / sum_{j in s} exp(u_j)

This is the natural model for the problem: exactly one champion per season, and the
probabilities of all playoff teams in a season sum to 1. A plain binary classifier
treats every team-season as independent and ignores that structure.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


class ConditionalLogit:
    def __init__(self, l2: float = 1.0):
        self.l2 = l2
        self.coef_ = None

    def _nll(self, beta, X, y, groups):
        u = X @ beta
        nll = 0.0
        grad = np.zeros_like(beta)
        for idx in groups:
            ug = u[idx]
            lse = logsumexp(ug)
            p = np.exp(ug - lse)
            nll -= ug[y[idx] == 1].sum() - lse
            grad -= X[idx][y[idx] == 1].sum(axis=0) - p @ X[idx]
        nll += 0.5 * self.l2 * beta @ beta
        grad += self.l2 * beta
        return nll, grad

    def fit(self, X, y, season):
        X = np.asarray(X, float)
        y = np.asarray(y, int)
        groups = [np.where(season == s)[0] for s in np.unique(season)]
        res = minimize(self._nll, np.zeros(X.shape[1]), args=(X, y, groups),
                       jac=True, method="L-BFGS-B")
        self.coef_ = res.x
        self.loglik_ = -(res.fun - 0.5 * self.l2 * res.x @ res.x)
        return self

    def predict_proba(self, X, season):
        u = np.asarray(X, float) @ self.coef_
        p = np.empty_like(u)
        for s in np.unique(season):
            idx = season == s
            p[idx] = np.exp(u[idx] - logsumexp(u[idx]))
        return p

import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold

from data import cat_cols

COST_FN = 5  # плохого заёмщика одобрили
COST_FP = 1  # хорошему отказали


def make(X, seed=0):
    return CatBoostClassifier(iterations=500, depth=4, learning_rate=0.05,
                              cat_features=cat_cols(X), random_seed=seed, verbose=0, allow_writing_files=False)


def fit(X, y, seed=0):
    return make(X, seed).fit(X, y)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cost(y, pred):
    fn = ((y == 1) & (pred == 0)).sum()
    fp = ((y == 0) & (pred == 1)).sum()
    return COST_FN * fn + COST_FP * fp


def oof_proba(X, y, seed=0, folds=5):
    p = np.zeros(len(X))
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for tr, va in skf.split(X, y):
        m = fit(X.iloc[tr], y.iloc[tr], seed)
        p[va] = m.predict_proba(X.iloc[va])[:, 1]
    return p


def pick_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    costs = [cost(y.values, (p > t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


class Shifted:
    """Обёртка, чтобы порог t превратился в 0.5. Нужно для DiCE, он режет по 0.5."""

    def __init__(self, model, t):
        self.model, self.t = model, t

    def predict_proba(self, X):
        p = self.model.predict_proba(X)[:, 1]
        q = 1 / (1 + np.exp(-(logit(p) - logit(np.array(self.t)))))
        return np.c_[1 - q, q]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)

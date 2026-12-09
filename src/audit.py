import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import NUM, sex, young
from model import fit, logit


def flip_sex(X):
    Z = X.copy()
    Z['personal_status'] = np.where(X['personal_status'] == 'A92', 'A91', 'A92')
    return Z


def flip_age(X):
    Z = X.copy()
    Z['age'] = np.where(X['age'] < 25, 30, 22)
    return Z


def oof_with_flips(X, y, seed=0, folds=5):
    """Предсказания на отложенных фолдах + те же строки с перевёрнутым полом/возрастом."""
    p = np.zeros(len(X)); ps = np.zeros(len(X)); pa = np.zeros(len(X))
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for tr, va in skf.split(X, y):
        m = fit(X.iloc[tr], y.iloc[tr], seed)
        v = X.iloc[va]
        p[va] = m.predict_proba(v)[:, 1]
        ps[va] = m.predict_proba(flip_sex(v))[:, 1]
        pa[va] = m.predict_proba(flip_age(v))[:, 1]
    return p, ps, pa


def group_metrics(y, pred, g):
    """g — булев массив (True = группа A). Возвращает ΔDP, ΔEO и отношение долей одобрения."""
    def rates(mask):
        yy, pp = y[mask], pred[mask]
        den = pp.mean()
        tpr = pp[yy == 1].mean() if (yy == 1).any() else np.nan
        fpr = pp[yy == 0].mean() if (yy == 0).any() else np.nan
        return den, tpr, fpr
    a, b = rates(g), rates(~g)
    dp = abs(a[0] - b[0])
    eo = max(abs(a[1] - b[1]), abs(a[2] - b[2]))
    appr = (1 - a[0]) / (1 - b[0]) if b[0] < 1 else np.nan
    return dp, eo, min(appr, 1 / appr) if appr else np.nan


def boot_ci(y, pred, g, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if g[i].all() or (~g[i]).all():
            continue
        out.append(group_metrics(y[i], pred[i], g[i]))
    out = np.array(out)
    return np.nanpercentile(out, [2.5, 97.5], axis=0)  # строки: низ/верх, столбцы: dp, eo, ratio


def flip_test(p, pflip, t):
    d0, d1 = p > t, pflip > t
    return float((d0 != d1).mean()), float(np.mean(logit(pflip) - logit(p)))


def proxy_auc(X, target, drop, seed=0):
    Z = X.drop(columns=drop)
    num = [c for c in Z.columns if c in NUM]
    cat = [c for c in Z.columns if c not in NUM]
    pre = ColumnTransformer([('n', StandardScaler(), num), ('c', OneHotEncoder(handle_unknown='ignore'), cat)])
    clf = make_pipeline(pre, LogisticRegression(max_iter=2000))
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    pr = cross_val_predict(clf, Z, target, cv=skf, method='predict_proba')[:, 1]
    auc = roc_auc_score(target, pr)
    clf.fit(Z, target)
    names = clf[0].get_feature_names_out()
    coef = clf[-1].coef_[0]
    top = sorted(zip(names, coef), key=lambda z: -abs(z[1]))[:5]
    return float(auc), [(n, float(c)) for n, c in top]

import numpy as np
import pandas as pd
import dice_ml

from data import NUM, ACTIONABLE, IMMUTABLE, cat_cols
from model import Shifted

INT_COLS = ['duration', 'credit_amount', 'installment_rate']


def make_dice(model, t, Xtr, ytr):
    df = Xtr.copy()
    df['target'] = ytr.values
    cont = ['duration', 'credit_amount', 'installment_rate', 'residence_since', 'age',
            'existing_credits', 'people_liable']
    d = dice_ml.Data(dataframe=df, continuous_features=cont, outcome_name='target')
    m = dice_ml.Model(model=Shifted(model, t), backend='sklearn')
    return dice_ml.Dice(d, m, method='genetic')


def ranges(Xtr):
    r = {}
    for c in ['duration', 'credit_amount', 'installment_rate']:
        r[c] = [float(Xtr[c].quantile(0.05)), float(Xtr[c].quantile(0.95))]
    return r


def make_cfs(exp, X, idx, Xtr, k=3):
    """Для каждого индекса из idx пытаемся найти k контрфактуалов. Возвращает {i: DataFrame}."""
    out = {}
    pr = ranges(Xtr)
    for i in idx:
        q = X.iloc[[i]]
        try:
            res = exp.generate_counterfactuals(q, total_CFs=k, desired_class=0,
                                               features_to_vary=ACTIONABLE, permitted_range=pr)
            cf = res.cf_examples_list[0].final_cfs_df
        except Exception:
            cf = None
        if cf is not None and len(cf):
            cf = cf.drop(columns='target', errors='ignore').copy()
            for c in INT_COLS:
                cf[c] = cf[c].astype(float).round().astype(int)
            for c in X.columns:
                if c not in NUM:
                    cf[c] = cf[c].astype(str)
            cf = cf[X.columns]
        out[i] = cf
    return out


def dist(a, b, mad):
    """Расстояние из постановки: числовые / MAD, категориальные 0-1."""
    d = 0.0
    for c in a.index:
        if c in NUM:
            d += abs(float(a[c]) - float(b[c])) / mad[c]
        else:
            d += float(a[c] != b[c])
    return d


def gower(a, B, rng_):
    """Gower-расстояние от строки a до всех строк B."""
    tot = np.zeros(len(B))
    for c in a.index:
        if c in NUM:
            tot += np.abs(B[c].values.astype(float) - float(a[c])) / rng_[c]
        else:
            tot += (B[c].values != a[c]).astype(float)
    return tot / len(a)


def cf_metrics(cfs, X, Xtr, model, t):
    mad = {c: max(float((Xtr[c] - Xtr[c].median()).abs().median()), 1.0) for c in NUM}
    rng_ = {c: max(float(Xtr[c].max() - Xtr[c].min()), 1.0) for c in NUM}
    pr = ranges(Xtr)
    valid, prox, spars, feas, plaus, plaus_real = [], [], [], [], [], []
    n_with = 0
    for i, cf in cfs.items():
        x = X.iloc[i]
        if cf is None or not len(cf):
            continue
        n_with += 1
        p = model.predict_proba(cf)[:, 1]
        for j in range(len(cf)):
            row = cf.iloc[j]
            valid.append(p[j] < t)
            prox.append(dist(x, row, mad))
            ch = [c for c in X.columns if str(row[c]) != str(x[c])]
            spars.append(len(ch))
            ok = all(c not in IMMUTABLE for c in ch) and all(
                pr[c][0] - 1 <= row[c] <= pr[c][1] + 1 for c in pr if c in ch)
            feas.append(ok)
            plaus.append(gower(row, Xtr, rng_).min())
        plaus_real.append(np.sort(gower(x, Xtr, rng_))[0])
    return dict(
        clients=len(cfs), clients_with_cf=n_with,
        validity=float(np.mean(valid)), proximity=float(np.mean(prox)),
        sparsity=float(np.mean(spars)), feasibility=float(np.mean(feas)),
        nn_dist_cf=float(np.mean(plaus)), nn_dist_real=float(np.mean(plaus_real)),
    )


def validity_on(models_thr, cfs):
    """Доля контрфактуалов, которые остаются валидными на других моделях (Рашомон)."""
    res = []
    for m, t in models_thr:
        ok = []
        for cf in cfs.values():
            if cf is None or not len(cf):
                continue
            ok += list(m.predict_proba(cf)[:, 1] < t)
        res.append(float(np.mean(ok)))
    return res

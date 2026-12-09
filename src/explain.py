import numpy as np
from catboost import Pool

from data import cat_cols, NUM


def shap_values(model, X):
    # у catboost свой treeshap, значения в логитах, последний столбец = базовое значение
    v = model.get_feature_importance(Pool(X, cat_features=cat_cols(X)), type='ShapValues')
    return v[:, :-1], v[:, -1]


def raw(model, X):
    return model.predict(Pool(X, cat_features=cat_cols(X)), prediction_type='RawFormulaVal')


def completeness(model, X):
    phi, base = shap_values(model, X)
    err = np.abs(phi.sum(1) + base - raw(model, X))
    return float(err.max())


def top_k(phi, k):
    return np.argsort(-np.abs(phi), axis=1)[:, :k]


def deletion(model, X, Xtr, k=3, seed=0):
    """Заменяем топ-k признаков по |phi| на медиану/моду из train и смотрим, как меняется логит.
    Сравниваем со случайными k признаками."""
    rng = np.random.default_rng(seed)
    phi, _ = shap_values(model, X)
    base = raw(model, X)
    fill = {c: (Xtr[c].median() if c in NUM else Xtr[c].mode()[0]) for c in X.columns}
    cols = list(X.columns)
    top = top_k(phi, k)

    def drop(idx):
        Z = X.copy()
        for i in range(len(Z)):
            for j in idx[i]:
                Z.iat[i, j] = fill[cols[j]]
        return np.abs(raw(model, Z) - base).mean()

    rnd = np.array([rng.choice(len(cols), k, replace=False) for _ in range(len(X))])
    return float(drop(top)), float(drop(rnd))


def jaccard_stability(models, X, ref_model, k=5):
    ref = top_k(shap_values(ref_model, X)[0], k)
    out = []
    for m in models:
        t = top_k(shap_values(m, X)[0], k)
        j = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(ref, t)]
        out.append(np.mean(j))
    return float(np.mean(out)), [float(o) for o in out]


def client_reasons(model, X, i, k=5):
    """Топ-k причин отказа для клиента i: признаки, которые толкают в сторону bad."""
    phi, _ = shap_values(model, X.iloc[[i]])
    phi = phi[0]
    order = np.argsort(-phi)[:k]
    return [(X.columns[j], X.iloc[i, j], float(phi[j])) for j in order if phi[j] > 0]

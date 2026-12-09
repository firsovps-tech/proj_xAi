import json, sys, time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, 'src')
import data, model, explain, cf, audit

SEED = 0
N_CF = int(sys.argv[1]) if len(sys.argv) > 1 else 40  # сколько отказанных клиентов считаем
R = {}
t0 = time.time()

X, y = data.load()
Xtr, Xte, ytr, yte = data.split(X, y, SEED)
Xtr, Xte = Xtr.reset_index(drop=True), Xte.reset_index(drop=True)
ytr, yte = ytr.reset_index(drop=True), yte.reset_index(drop=True)

# 1. модель и порог
p_oof = model.oof_proba(Xtr, ytr, SEED)
t = model.pick_threshold(ytr, p_oof)
m = model.fit(Xtr, ytr, SEED)
pte = m.predict_proba(Xte)[:, 1]
pred = (pte > t).astype(int)
R['model'] = dict(threshold=t, auc_test=float(roc_auc_score(yte, pte)),
                  denial_rate_test=float(pred.mean()),
                  cost_test=int(model.cost(yte.values, pred)),
                  cost_all_approve=int(model.cost(yte.values, np.zeros(len(yte), int))))
print('model', R['model'], round(time.time() - t0), 's')

# 2. SHAP
phi, _ = explain.shap_values(m, Xte)
glob = pd.Series(np.abs(phi).mean(0), index=X.columns).sort_values(ascending=False)
R['shap_global_top10'] = {k: float(v) for k, v in glob.head(10).items()}
R['shap_share'] = {c: float(glob[c] / glob.sum()) for c in ['personal_status', 'age']}
R['shap_completeness_maxerr'] = explain.completeness(m, Xte)
top_del, rnd_del = explain.deletion(m, Xte, Xtr, k=3, seed=SEED)
R['shap_deletion_k3'] = dict(top=top_del, random=rnd_del)

rng = np.random.default_rng(SEED)
boots = []
for b in range(10):
    i = rng.integers(0, len(Xtr), len(Xtr))
    boots.append(model.fit(Xtr.iloc[i], ytr.iloc[i], seed=100 + b))
js, js_all = explain.jaccard_stability(boots, Xte, m, k=5)
R['shap_stability_jaccard_top5'] = dict(mean=js, per_model=js_all)
print('shap done', round(time.time() - t0), 's')

# 3. контрфактуалы
denied = np.where(pred == 1)[0]
R['n_denied_test'] = int(len(denied))
idx = denied[:N_CF]
exp = cf.make_dice(m, t, Xtr, ytr)
t1 = time.time()
cfs = cf.make_cfs(exp, Xte, idx, Xtr, k=3)
R['cf_time_sec'] = round(time.time() - t1)
R['cf'] = cf.cf_metrics(cfs, Xte, Xtr, m, t)
others = [model.fit(Xtr, ytr, seed=200 + s) for s in range(5)]
R['cf_valid_on_other_seeds'] = cf.validity_on([(o, t) for o in others], cfs)
print('cf', R['cf'], round(time.time() - t0), 's')

# пример для клиента
ex = int(idx[0])
R['example_client'] = dict(
    p_bad=float(pte[ex]),
    reasons=[(a, str(b), round(c, 3)) for a, b, c in explain.client_reasons(m, Xte, ex)],
)
if cfs[ex] is not None:
    diff = []
    for j in range(len(cfs[ex])):
        row = cfs[ex].iloc[j]
        diff.append({c: f'{Xte.iloc[ex][c]} -> {row[c]}' for c in X.columns if str(row[c]) != str(Xte.iloc[ex][c])})
    R['example_client']['counterfactuals'] = diff

# 4. аудит, на предсказаниях отложенных фолдов по всем 1000 (в тесте слишком мало людей в группах)
p, ps, pa = audit.oof_with_flips(X, y, SEED)
yv = y.values
predall = (p > t).astype(int)
sx = data.sex(X) == 'f'
yg = data.young(X)
R['audit'] = {}
for name, g, pflip in [('sex_female_vs_male', sx, ps), ('age_lt25_vs_ge25', yg, pa)]:
    dp, eo, ratio = audit.group_metrics(yv, predall, g)
    ci = audit.boot_ci(yv, predall, g)
    fl, dl = audit.flip_test(p, pflip, t)
    R['audit'][name] = dict(
        n_group=int(g.sum()), denial_rate_group=float(predall[g].mean()),
        denial_rate_rest=float(predall[~g].mean()),
        dDP=float(dp), dDP_ci=[float(v) for v in ci[:, 0]],
        dEO=float(eo), dEO_ci=[float(v) for v in ci[:, 1]],
        approval_ratio=float(ratio), ratio_ci=[float(v) for v in ci[:, 2]],
        flip_share=fl, mean_logit_shift=dl)
auc_s, top_s = audit.proxy_auc(X, pd.Series(sx.astype(int)), ['personal_status'], SEED)
auc_a, top_a = audit.proxy_auc(X, pd.Series(yg.astype(int)), ['age'], SEED)
R['proxy'] = dict(sex_auc=auc_s, sex_top=top_s, young_auc=auc_a, young_top=top_a)
print('audit done', round(time.time() - t0), 's')

R['total_time_sec'] = round(time.time() - t0)
json.dump(R, open('results/results.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))

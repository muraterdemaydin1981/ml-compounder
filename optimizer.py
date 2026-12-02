import numpy as np
import pandas as pd

from predictor import nearest_distance


def check_spec(value, condition, target):
    if condition == "=":
        tolerance = abs(target) * 0.05 if abs(target) > 1e-9 else 1e-6
        return abs(value - target) <= tolerance
    if condition == ">=":
        return value >= target
    if condition == "<=":
        return value <= target
    return True


def generate_candidates(rng, base_phr, feature_columns, epdm_cols, active, limits, n):
    """Gerçek eğitim reçetelerinden türetilmiş adaylar: iki reçetenin karışımı + küçük
    gürültü. Böylece adaylar modelin bildiği bölgenin içinde ve çevresinde kalır."""
    f = len(feature_columns)
    idx = {c: i for i, c in enumerate(feature_columns)}
    epdm_idx = [idx[c] for c in epdm_cols]
    other_idx = [i for i in range(f) if i not in epdm_idx]

    i1 = rng.integers(0, len(base_phr), n)
    i2 = rng.integers(0, len(base_phr), n)
    a = rng.random((n, 1))
    P = a * base_phr[i1] + (1 - a) * base_phr[i2]
    P[:, other_idx] *= rng.uniform(0.85, 1.15, size=(n, len(other_idx)))

    for c in feature_columns:
        if not active.get(c, True):
            P[:, idx[c]] = 0.0

    # EPDM toplamı her zaman 100 phr
    E = P[:, epdm_idx]
    bad = E.sum(axis=1) <= 1e-9
    if bad.any():
        act = np.array([1.0 if active.get(c, True) else 0.0 for c in epdm_cols])
        E[bad] = rng.random((int(bad.sum()), len(epdm_idx))) * act
    P[:, epdm_idx] = E / E.sum(axis=1, keepdims=True) * 100

    # Kullanıcı limitleri
    for c in feature_columns:
        j = idx[c]
        if c in ("CB1", "CB2"):
            P[:, j] = np.minimum(P[:, j], limits["cb_max"])
        elif c == "Oil":
            P[:, j] = np.minimum(P[:, j], limits["oil_max"])
        elif c in ("White1", "White2"):
            P[:, j] = np.minimum(P[:, j], limits["white_max"])
        elif c == "Activators" and active.get(c, True):
            P[:, j] = np.clip(P[:, j], limits["activator_min"], limits["activator_max"])
        elif c == "S+Accelerators" and active.get(c, True):
            P[:, j] = np.clip(P[:, j], limits["cure_min"], limits["cure_max"])
    return P


def score_batch(pred, specs, total_phr, max_total_phr, dist=None, threshold=None):
    score = np.zeros(len(pred))
    score += (np.maximum(total_phr - max_total_phr, 0) / 100) ** 2 * 10

    for prop, rule in specs.items():
        if not rule["use"]:
            continue
        v = pred[prop].to_numpy()
        target, cond = rule["target"], rule["condition"]
        scale = abs(target) if abs(target) > 1e-9 else 1.0   # göreli sapma (tan δ gibi küçük değerler için de çalışır)
        if cond == "=":
            dev = (v - target) / scale
        elif cond == ">=":
            dev = np.maximum(target - v, 0) / scale
        else:
            dev = np.maximum(v - target, 0) / scale
        score += dev ** 2

    if dist is not None and threshold:
        score += 0.1 * (np.maximum(dist - threshold, 0) / threshold) ** 2   # alan dışı cezası
        score += 0.01 * dist / threshold                                    # eşitlikte bilinen bölge tercih edilir
    return score


def optimize_random_search(
    model,
    feature_columns,
    target_columns,
    epdm_cols,
    other_cols,
    specs,
    active,
    limits,
    n_candidates=5000,
    n_results=5,
    domain=None,
):
    if domain is None:
        raise ValueError("domain.pkl bulunamadı: önce train_hybrid.py çalıştırın.")

    rng = np.random.default_rng()
    base_phr = np.asarray(domain["X_phr"], dtype=float)
    threshold = domain["threshold"]

    P = generate_candidates(rng, base_phr, feature_columns, epdm_cols, active, limits, n_candidates)
    total = P.sum(axis=1)
    N = P / total[:, None] * 100

    pred = pd.DataFrame(model.predict(N), columns=target_columns)
    dist = nearest_distance(N, domain["X_norm"])
    score = score_batch(pred, specs, total, limits["max_total_phr"], dist, threshold)

    # En iyi n_results sonuç; birbirine çok benzeyen reçeteleri ele (min. 3 puan % kütle fark)
    chosen = []
    for i in np.argsort(score):
        if all(np.linalg.norm(N[i] - N[j]) > 3.0 for j in chosen):
            chosen.append(i)
        if len(chosen) == n_results:
            break

    return [{
        "score": float(score[i]),
        "recipe": {c: round(float(P[i, k]), 2) for k, c in enumerate(feature_columns)},
        "prediction": pred.iloc[i].to_dict(),
        "total_phr": float(total[i]),
        "distance": float(dist[i]),
        "in_domain": bool(dist[i] <= threshold),
    } for i in chosen]

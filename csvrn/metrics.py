# -*- coding: utf-8 -*-
"""Retrieval metrics and the joint distance weighting (Section 4.3).

Definitions
-----------
NN   : 1 if the top-1 gallery model is relevant.
FT   : recall over the first R results, R = number of relevant models.
ST   : recall over the first 2R results.
E    : harmonic mean of FT and ST, 2*FT*ST/(FT+ST).
DCG  : normalised DCG over the full ranking (IDCG with perfect ordering).
mAP  : mean over queries of AP = sum_k P@k * rel_k / R.

The joint distance is
    D_final = alpha * D_sketch + (1 - alpha) * D_view          (Eq. 5)
with
    alpha = mAP_s / (mAP_s + mAP_v)                             (Eq. 7).
"""
import numpy as np


def l2norm(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def cosine_distance(q, g):
    """1 - cosine similarity, shape [nq, ng]."""
    return 1.0 - l2norm(q) @ l2norm(g).T


def joint_distance(d_sketch, d_view, w):
    """Joint distance weighted retrieval (Eq. 5):
    d = alpha * d_sketch + (1 - alpha) * d_view."""
    assert 0.0 <= w <= 1.0, w
    return w * np.asarray(d_sketch) + (1.0 - w) * np.asarray(d_view)


def weight_from_map(map_sketch, map_view):
    """alpha = mAP_s / (mAP_s + mAP_v) (Eq. 7)."""
    total = map_sketch + map_view
    if total <= 0:
        return 0.5
    return map_sketch / total


def _dcg(rel):
    rel = np.asarray(rel, dtype=np.float64)
    if rel.size == 0:
        return 0.0
    disc = 1.0 / np.log2(np.arange(2, rel.size + 2))
    return float((rel * disc).sum())


def metrics_from_distance(dist, q_labels, g_labels, q_models, g_models):
    """Compute NN/FT/ST/E/DCG/mAP from a [nq, ng] distance matrix."""
    dist = np.asarray(dist)
    nq, ng = dist.shape
    q_labels = np.asarray(q_labels)
    g_labels = np.asarray(g_labels)
    q_models = np.asarray(q_models)
    g_models = np.asarray(g_models)

    nn, ft_l, st_l, e_l, dcg_l, ap_l = [], [], [], [], [], []
    skipped = 0

    for i in range(nq):
        order = np.argsort(dist[i], kind="stable")
        # drop the query's own model from the ranking
        order = order[g_models[order] != q_models[i]]
        rel = (g_labels[order] == q_labels[i]).astype(np.float64)
        R = int(rel.sum())
        if R == 0:
            skipped += 1
            continue

        nn.append(float(rel[0]))
        ft = rel[:R].sum() / R
        st = rel[:2 * R].sum() / R
        ft_l.append(ft)
        st_l.append(st)
        e_l.append(2 * ft * st / (ft + st) if (ft + st) > 0 else 0.0)

        # nDCG over the whole ranking
        idcg = _dcg(np.ones(R))
        dcg_l.append(_dcg(rel) / idcg if idcg > 0 else 0.0)

        # AP
        hits = np.cumsum(rel)
        prec = hits / np.arange(1, rel.size + 1)
        ap_l.append(float((prec * rel).sum() / R))

    if skipped:
        print(f"[retrieval] skipped {skipped}/{nq} queries with no relevant model")

    def m(v):
        return float(np.mean(v)) if len(v) else 0.0

    return dict(NN=m(nn), FT=m(ft_l), ST=m(st_l), E=m(e_l),
                DCG=m(dcg_l), mAP=m(ap_l), n_queries=len(nn),
                n_gallery=ng, skipped=skipped)


def aggregate_gallery(feats, labels, model_ids):
    """Average features per CAD model -> (feats, labels, model_ids)."""
    keys = {}
    for f, y, m in zip(feats, labels, model_ids):
        keys.setdefault(m, []).append((f, y))
    out_f, out_y, out_m = [], [], []
    for m, items in keys.items():
        out_f.append(np.mean([it[0] for it in items], axis=0))
        out_y.append(items[0][1])
        out_m.append(m)
    return np.stack(out_f), np.array(out_y), np.array(out_m)


def self_test():
    """Sanity check of the metric implementation on synthetic data."""
    rng = np.random.default_rng(0)
    # 5 classes x 10 models; perfect features -> all metrics 1
    feats, labels, models = [], [], []
    for c in range(5):
        for m in range(10):
            feats.append(np.eye(5)[c] + 0.01 * rng.standard_normal(5))
            labels.append(c)
            models.append(f"{c}#{m}")
    feats = np.stack(feats)
    dist = cosine_distance(feats, feats)
    r = metrics_from_distance(dist, labels, labels, models, models)
    assert r["NN"] > 0.99 and r["FT"] > 0.99 and r["mAP"] > 0.99, r

    # random features -> close to chance level (~1/5 for NN)
    feats = rng.standard_normal((50, 8))
    dist = cosine_distance(feats, feats)
    r2 = metrics_from_distance(dist, labels, labels, models, models)
    print(f"[self-test] perfect={ {k: round(v, 3) for k, v in r.items() if isinstance(v, float)} }")
    print(f"[self-test] random ={ {k: round(v, 3) for k, v in r2.items() if isinstance(v, float)} }")

    # fusion: identical branches -> same result for any w
    w = weight_from_map(0.8, 0.4)
    assert abs(w - 2 / 3) < 1e-9
    d = joint_distance(dist, dist, w)
    assert np.allclose(d, dist)
    print("[self-test] fusion formula OK, w =", round(w, 4))


if __name__ == "__main__":
    self_test()

"""Top-level evaluation harness for centroid building methods.

Runs sanity (in-sample, all KCs) and 5-fold held-out (KCs with n>=n_min prompts)
per (encoder x instruction x method), emits a markdown report.

Run:
    cd profiler && uv run python ../eval.py
    cd profiler && uv run python ../eval.py --encoders F2LLM-v2-0.6B
    cd profiler && uv run python ../eval.py --instructions none B
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
PROFILER = ROOT / "profiler"
MODELS = PROFILER / "models"


# ---- instruction registry ----------------------------------------------------

INSTRUCTIONS = {
    "none": "",
    "A": "Classify the engineering statics knowledge component corresponding to this problem.",
    "B": "Given an engineering statics problem, retrieve the matching knowledge component label.",
    "C": "Identify the engineering statics concept used in this problem.",
    "D": "Encode the topic of this engineering statics problem.",
    "E": "Retrieve semantically similar text to this engineering statics problem.",
}


# ---- method registry ---------------------------------------------------------
# Methods grouped by ablation axis. `default` = baseline (wmean, no transform).
# Each ablation changes exactly one axis vs default.

METHODS = [
    "baseline",         # default: wmean + cos centroid
    # Group A: Aggregator
    "median",
    "trimmed_20",
    # Group B: Pre-transform
    "gms",              # global mean subtract
    # Group C: Post-transform (negative sampling)
    "hard_neg_10",      # c - 1.0 * c_nearest  (broken, kept for reference)
    "softhard_05",      # c - 0.5 * c_nearest
    "softhard_03",      # c - 0.3 * c_nearest
    "multihard_5_03",   # c - 0.3 * mean(top-5 sisters)
    "multihard_5_05",   # c - 0.5 * mean(top-5 sisters)
    # Group D: Score function (no centroid, query against training prompts)
    "knn_1",
    "knn_3",
    "knn_5",
    "knn_7",
    "knn_min_3",  # min(top-3) = 3rd-nearest cosine
    "knn_min_5",
    "knn_min_7",
]

KNN_METHODS = {"knn_1", "knn_3", "knn_5", "knn_7",
               "knn_min_3", "knn_min_5", "knn_min_7"}


# ---- data loading ------------------------------------------------------------

def load_statics(statics_dir):
    statics_dir = Path(statics_dir).expanduser().resolve()

    f2011 = set()
    with (statics_dir / "kc_list.csv").open() as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split(",")
            if parts[0] == "F2011":
                f2011.add(parts[2])

    pair_weight = {}
    prompt_kcs = defaultdict(set)
    for line in (statics_dir / "problems.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        for q in p.get("questions", []):
            prompt = (q.get("prompt") or "").strip()
            if not prompt:
                continue
            for inp in q.get("inputs", []):
                kcs = inp.get("kc") or []
                if not kcs:
                    continue
                w = 1.0 / len(kcs)
                for kc in kcs:
                    pair_weight[(kc, prompt)] = pair_weight.get((kc, prompt), 0.0) + w
                    prompt_kcs[prompt].add(kc)

    return pair_weight, dict(prompt_kcs), f2011


def _make_prompt_prefix(encoder, instruction):
    """Read encoder's prompt template, substitute custom instruction.
    Each family has slightly different format (Qwen3: no trailing space after
    `Query:`; F2LLM/harrier: trailing space)."""
    if not instruction:
        return ""
    cfg_path = MODELS / encoder / "config_sentence_transformers.json"
    if cfg_path.exists():
        try:
            cfg = json.load(cfg_path.open())
            prompts = cfg.get("prompts") or {}
            for v in prompts.values():
                if isinstance(v, str) and v.startswith("Instruct:") and "\nQuery" in v:
                    suffix = v[v.find("\nQuery"):]
                    return f"Instruct: {instruction}{suffix}"
        except (json.JSONDecodeError, OSError):
            pass
    return f"Instruct: {instruction}\nQuery: "


def embed_prompts(encoder, prompts, batch_size=16, instruction=None):
    model = SentenceTransformer(str(MODELS / encoder), trust_remote_code=True)
    prefix = _make_prompt_prefix(encoder, instruction)
    texts = [prefix + p for p in prompts] if prefix else list(prompts)
    emb = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=False)
    return {p: emb[i] for i, p in enumerate(prompts)}


# ---- centroid building & post-transforms -------------------------------------

def _normalize_rows(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _trimmed_mean(vs, ws, trim_pct=0.2):
    if len(vs) <= 2:
        return (ws[:, None] * vs).sum(0) / ws.sum()
    initial = (ws[:, None] * vs).sum(0) / ws.sum()
    initial_n = initial / (np.linalg.norm(initial) or 1.0)
    sims = vs @ initial_n
    n_keep = max(1, int(len(vs) * (1 - trim_pct)))
    keep = np.argsort(-sims)[:n_keep]
    return (ws[keep, None] * vs[keep]).sum(0) / ws[keep].sum()


def _hard_neg(centroids, alpha=1.0, top_k=1):
    """Centroid - alpha * (mean of top_k nearest sister centroids), then L2 renorm."""
    sim = centroids @ centroids.T
    np.fill_diagonal(sim, -np.inf)
    if top_k == 1:
        nearest_idx = np.argmax(sim, axis=1)
        neg = centroids[nearest_idx]
    else:
        top_k_idx = np.argsort(-sim, axis=1)[:, :top_k]  # (n, k)
        neg = centroids[top_k_idx].mean(axis=1)
    refined = centroids - alpha * neg
    return _normalize_rows(refined)


def _method_uses_gms(method):
    return method == "gms"


def _aggregator_for(method):
    """Returns 'median', 'trimmed', or 'wmean'."""
    if method == "median":
        return "median"
    if method == "trimmed_20":
        return "trimmed"
    return "wmean"


def _post_for(method):
    """Returns (alpha, top_k) for hard-neg post-transform, or None."""
    if method == "hard_neg_10":
        return (1.0, 1)
    if method == "softhard_05":
        return (0.5, 1)
    if method == "softhard_03":
        return (0.3, 1)
    if method == "multihard_5_03":
        return (0.3, 5)
    if method == "multihard_5_05":
        return (0.5, 5)
    return None


def build_centroids(pair_weight, prompt_emb, kcs, method, global_mean):
    """Build (n_kcs, dim) centroid matrix. Not used for KNN methods."""
    by_kc = defaultdict(list)
    kcs_set = set(kcs)
    for (kc, prompt), w in pair_weight.items():
        if kc in kcs_set:
            by_kc[kc].append((prompt, w))

    dim = next(iter(prompt_emb.values())).shape[0]
    out = np.zeros((len(kcs), dim), dtype=np.float32)
    use_gms = _method_uses_gms(method)
    agg = _aggregator_for(method)

    for i, kc in enumerate(kcs):
        items = by_kc.get(kc, [])
        if not items:
            continue
        ws = np.array([w for _, w in items], dtype=np.float32)
        vs = np.stack([prompt_emb[p] for p, _ in items])
        if use_gms:
            vs = vs - global_mean

        if agg == "median":
            c = np.median(vs, axis=0)
        elif agg == "trimmed":
            c = _trimmed_mean(vs, ws)
        else:
            c = (ws[:, None] * vs).sum(0) / ws.sum()

        n = np.linalg.norm(c)
        if n > 0:
            c = c / n
        out[i] = c

    post = _post_for(method)
    if post is not None:
        alpha, top_k = post
        out = _hard_neg(out, alpha=alpha, top_k=top_k)
    return out


def transform_query(emb, method, global_mean):
    """Apply same pre-transform as build (only `gms` transforms the query)."""
    if _method_uses_gms(method):
        emb = emb - global_mean
        n = np.linalg.norm(emb)
        if n > 0:
            emb = emb / n
    return emb


# ---- KNN scoring -------------------------------------------------------------

def knn_score(query_embs, train_emb_matrix, train_kc_mask, eligible_kcs, k, agg="mean"):
    """For each query, score each KC from cos to its training prompts.

    train_kc_mask: (n_kcs, n_train) bool which prompts have each KC label.
    agg: "mean" = mean of top-k cosines, "min" = min of top-k (= k-th nearest).
    Returns: (n_queries, n_kcs) score matrix.
    """
    cos = query_embs @ train_emb_matrix.T  # (n_q, n_train)
    n_q, _ = cos.shape
    n_kcs = len(eligible_kcs)
    scores = np.full((n_q, n_kcs), -np.inf, dtype=np.float32)
    for ki in range(n_kcs):
        mask = train_kc_mask[ki]
        if not mask.any():
            continue
        kc_cos = cos[:, mask]
        n_train_kc = kc_cos.shape[1]
        eff_k = min(k, n_train_kc)
        if eff_k == 1:
            scores[:, ki] = kc_cos.max(axis=1)
            continue
        if eff_k >= n_train_kc:
            top_vals = kc_cos
        else:
            top_vals = np.partition(kc_cos, -eff_k, axis=1)[:, -eff_k:]
        if agg == "min":
            scores[:, ki] = top_vals.min(axis=1)
        else:
            scores[:, ki] = top_vals.mean(axis=1)
    return scores


def _knn_score_for_eval(method):
    """Returns (k, agg) or None. agg in {"mean", "min"}."""
    if method.startswith("knn_min_"):
        try:
            return int(method.split("_")[2]), "min"
        except (IndexError, ValueError):
            return None
    if method.startswith("knn_"):
        try:
            return int(method.split("_", 1)[1]), "mean"
        except (IndexError, ValueError):
            return None
    return None


# ---- evaluation --------------------------------------------------------------

def topk_eval_from_scores(score_matrix, query_labels, kcs, ks=(1, 3, 5)):
    order = np.argsort(-score_matrix, axis=1)
    hits = {k: 0 for k in ks}
    top1 = []
    n = 0
    for i, labels in enumerate(query_labels):
        if not labels:
            continue
        for k in ks:
            top_k_kcs = {kcs[j] for j in order[i, :k]}
            if labels & top_k_kcs:
                hits[k] += 1
        top1.append(kcs[order[i, 0]])
        n += 1
    return {
        **{f"top-{k}": (hits[k] / n if n else 0) for k in ks},
        "n": n,
        "unique_top1": len(set(top1)),
    }


def sanity_eval(pair_weight, prompt_emb, prompt_kcs, method, global_mean):
    kcs = sorted({kc for (kc, _) in pair_weight})
    prompts = sorted(prompt_kcs.keys())

    knn_spec = _knn_score_for_eval(method)
    if knn_spec is not None:
        knn_k, knn_agg = knn_spec
        train_emb = np.stack([prompt_emb[p] for p in prompts])
        train_kc_mask = np.array([[kc in prompt_kcs[p] for p in prompts] for kc in kcs])
        Q = train_emb  # same prompts for in-sample sanity
        scores = knn_score(Q, train_emb, train_kc_mask, kcs, knn_k, agg=knn_agg)
        # for self-prompt, exclude self-match (cos to itself = 1.0 is trivially top)
        # we mask the diagonal column in train_kc_mask sense: subtract self contribution
        # Easiest: zero out diagonal in cos before scoring
        # but we computed score per-KC via topk over masked cols; harder to deduct self.
        # For sanity, just allow self-match (this matches centroid sanity which also
        # uses self-prompt-built centroid). The result is in-sample by design.
    else:
        centroids = build_centroids(pair_weight, prompt_emb, kcs, method, global_mean)
        qe = np.stack([transform_query(prompt_emb[p], method, global_mean) for p in prompts])
        scores = qe @ centroids.T

    ql = [prompt_kcs[p] for p in prompts]
    res = topk_eval_from_scores(scores, ql, kcs)
    res["n_kcs"] = len(kcs)
    return res


def stratified_folds(eligible_kcs, kc_prompts, folds, seed):
    rng = np.random.default_rng(seed)
    sorted_kcs = sorted(eligible_kcs, key=lambda k: len(kc_prompts[k]))
    assigned = {}
    fold_sizes = [0] * folds
    for kc in sorted_kcs:
        prompts = list(kc_prompts[kc])
        rng.shuffle(prompts)
        for p in prompts:
            if p in assigned:
                continue
            f = int(np.argmin(fold_sizes))
            assigned[p] = f
            fold_sizes[f] += 1
    groups = [set() for _ in range(folds)]
    for p, f in assigned.items():
        groups[f].add(p)
    return groups


def kfold_eval(pair_weight, prompt_emb, prompt_kcs, method, all_unique_prompts,
               folds, seed, n_min):
    """5-fold stratified held-out evaluation.

    - Prediction space: eligible KCs only (n_unique_prompts >= n_min).
    - Fold split: stratified per-KC (greedy smallest-first).
    - GMS (for `gms` method): recomputed per fold from training prompts.
    """
    kc_prompts = defaultdict(set)
    for (kc, prompt) in pair_weight:
        kc_prompts[kc].add(prompt)
    eligible_kcs = sorted([kc for kc, ps in kc_prompts.items() if len(ps) >= n_min])
    eligible_set = set(eligible_kcs)
    eligible_prompts = {p for kc in eligible_kcs for p in kc_prompts[kc]}

    fold_groups = stratified_folds(eligible_kcs, kc_prompts, folds, seed)
    knn_spec = _knn_score_for_eval(method)

    hits = {1: 0, 3: 0, 5: 0}
    top1 = []
    n = 0
    for test_prompts in fold_groups:
        train_prompts = [p for p in all_unique_prompts if p not in test_prompts]
        if _method_uses_gms(method):
            fold_global_mean = np.stack([prompt_emb[p] for p in train_prompts]).mean(axis=0)
        else:
            fold_global_mean = None

        test_ps = sorted(test_prompts)

        if knn_spec is not None:
            knn_k, knn_agg = knn_spec
            train_emb_mat = np.stack([prompt_emb[p] for p in train_prompts])
            train_kc_mask = np.array(
                [[kc in prompt_kcs[p] for p in train_prompts] for kc in eligible_kcs]
            )
            Q = np.stack([prompt_emb[p] for p in test_ps])
            score_mat = knn_score(Q, train_emb_mat, train_kc_mask, eligible_kcs, knn_k, agg=knn_agg)
        else:
            train_pw = {(kc, p): w for (kc, p), w in pair_weight.items()
                        if p not in test_prompts}
            centroids = build_centroids(train_pw, prompt_emb, eligible_kcs,
                                        method, fold_global_mean)
            Q = np.stack([transform_query(prompt_emb[p], method, fold_global_mean)
                          for p in test_ps])
            score_mat = Q @ centroids.T

        order = np.argsort(-score_mat, axis=1)
        for i, p in enumerate(test_ps):
            labels = prompt_kcs[p] & eligible_set
            if not labels:
                continue
            for k in (1, 3, 5):
                top_k_kcs = {eligible_kcs[j] for j in order[i, :k]}
                if labels & top_k_kcs:
                    hits[k] += 1
            top1.append(eligible_kcs[order[i, 0]])
            n += 1
    return {
        **{f"top-{k}": (hits[k] / n if n else 0) for k in (1, 3, 5)},
        "n": n,
        "unique_top1": len(set(top1)),
        "n_kcs_eligible": len(eligible_kcs),
        "n_prompts_eligible": len(eligible_prompts),
    }


# ---- report ------------------------------------------------------------------

SANITY_MARKER = "<!-- append:sanity -->"
KFOLD_MARKER = "<!-- append:kfold -->"

TEMPLATE = """# Eval Report

- Latest run: {date}
- Statics: `{statics_dir}`
- Folds: {folds}, seed: {seed}, n_min (per KC): {n_min}
- KCs used: {n_kcs}, unique prompts: {n_prompts}

## Sanity (in-sample, all KCs)

| Run | Inst | Encoder | Method | top-1 | top-3 | top-5 | uKC top-1 | n |
|---|---|---|---|---:|---:|---:|---:|---:|
{SANITY_MARKER}

## 5-fold held-out

- Eligible KCs (>= {n_min} unique prompts): {n_kcs_e}
- Test prompts: {n_pr_e}
- Prediction space: eligible {n_kcs_e} centroids
- Fold split: stratified per-KC (greedy smallest-first)
- GMS (for `gms` method): recomputed per fold from training prompts

| Run | Inst | Encoder | Method | top-1 | top-3 | top-5 | uKC top-1 | n |
|---|---|---|---|---:|---:|---:|---:|---:|
{KFOLD_MARKER}
"""


def write_report(output_path, meta, rows):
    run_id = meta["date"][:16].replace("T", " ")
    elig = rows[0]["kfold"] if rows else {}
    n_kcs_e = elig.get("n_kcs_eligible", "?")
    n_pr_e = elig.get("n_prompts_eligible", "?")

    sanity_lines = []
    kfold_lines = []
    for r in rows:
        s = r["sanity"]
        sanity_lines.append(
            f"| {run_id} | {r['inst']} | {r['encoder']} | {r['method']} | "
            f"{s['top-1']:.3f} | {s['top-3']:.3f} | {s['top-5']:.3f} | "
            f"{s['unique_top1']}/{s['n_kcs']} | {s['n']} |"
        )
        k = r["kfold"]
        kfold_lines.append(
            f"| {run_id} | {r['inst']} | {r['encoder']} | {r['method']} | "
            f"{k['top-1']:.3f} | {k['top-3']:.3f} | {k['top-5']:.3f} | "
            f"{k['unique_top1']}/{n_kcs_e} | {k['n']} |"
        )

    if output_path.exists():
        text = output_path.read_text(encoding="utf-8")
        if SANITY_MARKER in text and KFOLD_MARKER in text:
            text = text.replace(SANITY_MARKER,
                                "\n".join(sanity_lines) + "\n" + SANITY_MARKER)
            text = text.replace(KFOLD_MARKER,
                                "\n".join(kfold_lines) + "\n" + KFOLD_MARKER)
            text = re.sub(r"^- Latest run: .+$", f"- Latest run: {meta['date']}",
                          text, count=1, flags=re.MULTILINE)
            output_path.write_text(text, encoding="utf-8")
            return

    text = TEMPLATE.format(
        date=meta["date"],
        statics_dir=meta["statics_dir"],
        folds=meta["folds"], seed=meta["seed"], n_min=meta["n_min"],
        n_kcs=meta["n_kcs"], n_prompts=meta["n_prompts"],
        n_kcs_e=n_kcs_e, n_pr_e=n_pr_e,
        SANITY_MARKER=SANITY_MARKER, KFOLD_MARKER=KFOLD_MARKER,
    )
    text = text.replace(SANITY_MARKER, "\n".join(sanity_lines) + "\n" + SANITY_MARKER)
    text = text.replace(KFOLD_MARKER, "\n".join(kfold_lines) + "\n" + KFOLD_MARKER)
    text = text.replace(SANITY_MARKER, "")
    text = text.replace(KFOLD_MARKER, "")
    output_path.write_text(text, encoding="utf-8")


# ---- main --------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Eval centroid methods (sanity + 5-fold).")
    ap.add_argument("--encoders", nargs="+", default=["F2LLM-v2-0.6B"])
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--instructions", nargs="+", default=["B"],
                    choices=list(INSTRUCTIONS.keys()))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-min", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--statics-dir", default=os.environ.get("STATICS_DIR"),
                    required="STATICS_DIR" not in os.environ,
                    help="Statics2011 derived dir with problems.jsonl + kc_list.csv "
                         "(env: STATICS_DIR)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--output", type=Path, default=ROOT / "outputs" / "eval_report.log")
    args = ap.parse_args()

    pair_weight, prompt_kcs, f2011 = load_statics(args.statics_dir)
    used_kcs = sorted({kc for (kc, _) in pair_weight})
    unique_prompts = sorted({p for (_, p) in pair_weight})
    print(f"loaded: {len(unique_prompts)} prompts, {len(used_kcs)} used KCs")

    rows = []
    for encoder in args.encoders:
        for inst_label in args.instructions:
            inst_text = INSTRUCTIONS[inst_label] or None
            print(f"\n=== {encoder} / inst={inst_label} ===")
            prompt_emb = embed_prompts(encoder, unique_prompts, args.batch_size,
                                       instruction=inst_text)
            all_emb = np.stack([prompt_emb[p] for p in unique_prompts])
            global_mean = all_emb.mean(axis=0)

            for method in args.methods:
                print(f"  [{method}]")
                san = sanity_eval(pair_weight, prompt_emb, prompt_kcs, method, global_mean)
                kf = kfold_eval(pair_weight, prompt_emb, prompt_kcs, method, unique_prompts,
                                args.folds, args.seed, args.n_min)
                print(f"    sanity top-1: {san['top-1']:.3f}  "
                      f"kfold top-1: {kf['top-1']:.3f}")
                rows.append({
                    "encoder": encoder, "method": method, "inst": inst_label,
                    "sanity": san, "kfold": kf,
                })

    meta = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "statics_dir": "$STATICS_DIR",  # keep local paths out of the report
        "folds": args.folds, "seed": args.seed, "n_min": args.n_min,
        "n_kcs": len(used_kcs), "n_prompts": len(unique_prompts),
    }
    write_report(args.output, meta, rows)
    print(f"\nwrote: {args.output}")


if __name__ == "__main__":
    sys.exit(main() or 0)

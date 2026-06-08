"""Focused diagnostic analysis. Supports multi-method comparison + margin curve plot.

Outputs (under outputs/ by default):
- analysis_detail_{method}.jsonl: per-test-prompt result per method
- analysis_report.log: aggregated tables (per-KC, sample-count strata, confidence, margin)
- analysis_margin_curve.png: margin -> precision-coverage curve, one line per method

Run:
    cd profiler && uv run python ../analyze.py
    cd profiler && uv run python ../analyze.py --methods knn_1 knn_3 knn_5 knn_7
"""

import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from eval import (  # noqa: E402
    INSTRUCTIONS, METHODS,
    build_centroids, embed_prompts, knn_score, load_statics,
    stratified_folds, transform_query,
)


def kfold_detailed(pair_weight, prompt_emb, prompt_kcs, method, all_unique_prompts,
                   folds, seed, n_min):
    kc_prompts = defaultdict(set)
    for (kc, prompt) in pair_weight:
        kc_prompts[kc].add(prompt)
    eligible_kcs = sorted([kc for kc, ps in kc_prompts.items() if len(ps) >= n_min])
    eligible_set = set(eligible_kcs)
    kc_to_idx = {kc: i for i, kc in enumerate(eligible_kcs)}

    fold_groups = stratified_folds(eligible_kcs, kc_prompts, folds, seed)
    knn_spec = None
    if method.startswith("knn_min_"):
        knn_spec = (int(method.split("_")[2]), "min")
    elif method.startswith("knn_"):
        knn_spec = (int(method.split("_", 1)[1]), "mean")

    records = []
    for fold_idx, test_prompts in enumerate(fold_groups):
        train_prompts = [p for p in all_unique_prompts if p not in test_prompts]
        fold_gms = None
        if method == "gms":
            fold_gms = np.stack([prompt_emb[p] for p in train_prompts]).mean(axis=0)
        test_ps = sorted(test_prompts)

        if knn_spec is not None:
            knn_k, knn_agg = knn_spec
            train_emb_mat = np.stack([prompt_emb[p] for p in train_prompts])
            train_kc_mask = np.array(
                [[kc in prompt_kcs[p] for p in train_prompts] for kc in eligible_kcs]
            )
            Q = np.stack([prompt_emb[p] for p in test_ps])
            score_mat = knn_score(Q, train_emb_mat, train_kc_mask, eligible_kcs,
                                  knn_k, agg=knn_agg)
            # also compute max-cos per KC for unified margin definition
            raw_cos = Q @ train_emb_mat.T
            max_cos_mat = np.full((len(Q), len(eligible_kcs)), -np.inf, dtype=np.float32)
            for _ki, _mask in enumerate(train_kc_mask):
                if _mask.any():
                    max_cos_mat[:, _ki] = raw_cos[:, _mask].max(axis=1)
        else:
            train_pw = {(kc, p): w for (kc, p), w in pair_weight.items()
                        if p not in test_prompts}
            centroids = build_centroids(train_pw, prompt_emb, eligible_kcs,
                                        method, fold_gms)
            Q = np.stack([transform_query(prompt_emb[p], method, fold_gms)
                          for p in test_ps])
            score_mat = Q @ centroids.T

        order = np.argsort(-score_mat, axis=1)
        for i, p in enumerate(test_ps):
            labels = prompt_kcs[p] & eligible_set
            if not labels:
                continue
            top5_idx = order[i, :5]
            top5 = [(eligible_kcs[j], float(score_mat[i, j])) for j in top5_idx]
            best_rank = min(
                int(np.where(order[i] == kc_to_idx[lbl])[0][0]) + 1
                for lbl in labels
            )
            # Margin definition:
            # - KNN methods: max-cos diff per KC (max cos to top-1 KC prompts - max to top-2 KC prompts)
            # - Centroid methods: score diff (= centroid cos diff)
            if knn_spec is not None:
                margin = float(max_cos_mat[i, top5_idx[0]] - max_cos_mat[i, top5_idx[1]])
            else:
                margin = float(top5[0][1] - top5[1][1])
            records.append({
                "fold": fold_idx,
                "prompt": p[:200],
                "gt_kcs": sorted(labels),
                "n_kcs": len(labels),
                "top5": top5,
                "best_rank": best_rank,
                "top1_correct": top5[0][0] in labels,
                "top3_correct": any(top5[k][0] in labels for k in range(3)),
                "top5_correct": any(top5[k][0] in labels for k in range(5)),
                "top1_score": top5[0][1],
                "top1_minus_top2": margin,
            })
    return records, eligible_kcs, kc_prompts


def overall_metrics(records):
    n = len(records)
    return {
        "n": n,
        "top-1": sum(r["top1_correct"] for r in records) / n if n else 0,
        "top-3": sum(r["top3_correct"] for r in records) / n if n else 0,
        "top-5": sum(r["top5_correct"] for r in records) / n if n else 0,
    }


def per_kc_stats(records, eligible_kcs, kc_prompts):
    by_kc = defaultdict(list)
    for r in records:
        for lbl in r["gt_kcs"]:
            by_kc[lbl].append((r["top1_correct"], r["top5"][0][0]))
    rows = []
    for kc in eligible_kcs:
        items = by_kc.get(kc, [])
        if not items:
            continue
        n = len(items)
        n_correct = sum(1 for c, _ in items if c)
        wrong_preds = Counter([pred for c, pred in items if not c])
        top_wrong = wrong_preds.most_common(1)[0] if wrong_preds else (None, 0)
        rows.append({
            "kc": kc,
            "n_prompts": len(kc_prompts[kc]),
            "n_evals": n,
            "n_correct": n_correct,
            "acc": n_correct / n if n else 0.0,
            "top_wrong_pred": top_wrong[0],
            "top_wrong_n": top_wrong[1],
        })
    return rows


def sample_count_strata(records, kc_prompts):
    strata = [(3, 4), (5, 9), (10, 999)]
    bucket = defaultdict(list)
    for r in records:
        min_n = min(len(kc_prompts[k]) for k in r["gt_kcs"])
        for lo, hi in strata:
            if lo <= min_n <= hi:
                bucket[(lo, hi)].append(r)
                break
    rows = []
    for lo, hi in strata:
        rs = bucket[(lo, hi)]
        if not rs:
            continue
        label = f"n={lo}-{hi}" if hi < 100 else f"n>={lo}"
        rows.append({
            "stratum": label,
            "n_test": len(rs),
            "top1": sum(r["top1_correct"] for r in rs) / len(rs),
            "top3": sum(r["top3_correct"] for r in rs) / len(rs),
            "top5": sum(r["top5_correct"] for r in rs) / len(rs),
        })
    return rows


def margin_hit_rate_curve(records, max_margin=0.20, step=0.005):
    """Sweep margin threshold from 0 to max_margin (step 0.005).

    margin   = top-1 cosine - top-2 cosine (per prediction).
    coverage = fraction of predictions whose margin >= threshold.
    hit_rate = top-1 hit rate among those predictions.
    """
    n = len(records)
    out = []
    thresholds = np.arange(0.0, max_margin + step / 2, step)
    for m in thresholds:
        kept = [r for r in records if r["top1_minus_top2"] >= m]
        if not kept:
            continue
        hit_rate = sum(r["top1_correct"] for r in kept) / len(kept)
        out.append({
            "margin_threshold": float(m),
            "coverage": len(kept) / n,
            "hit_rate": hit_rate,
            "k": len(kept),
        })
    return out


def plot_margin_vs_hit_rate(method_to_curve, output_path, max_margin=0.20):
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, curve in method_to_curve.items():
        xs = [pt["margin_threshold"] for pt in curve]
        ys = [pt["hit_rate"] for pt in curve]
        ax.plot(xs, ys, label=method, linewidth=1.5)
    ax.set_xlabel("Margin")
    ax.set_ylabel("Top-1 Precision in Coverage")
    ax.set_title("Margin vs Precision in Coverage")
    ax.set_xlim(0.0, max_margin)
    ax.set_ylim(0.4, 1.02)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_margin_vs_coverage(method_to_curve, output_path, max_margin=0.20):
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, curve in method_to_curve.items():
        xs = [pt["margin_threshold"] for pt in curve]
        ys = [pt["coverage"] for pt in curve]
        ax.plot(xs, ys, label=method, linewidth=1.5)
    ax.set_xlabel("Margin")
    ax.set_ylabel("Coverage (fraction with margin >= threshold)")
    ax.set_title("Margin vs Coverage")
    ax.set_xlim(0.0, max_margin)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_margin_vs_precision(method_to_curve, output_path, max_margin=0.20):
    """Precision = Coverage * Top-1 hit rate = correct_kept / total."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, curve in method_to_curve.items():
        xs = [pt["margin_threshold"] for pt in curve]
        ys = [pt["coverage"] * pt["hit_rate"] for pt in curve]
        ax.plot(xs, ys, label=method, linewidth=1.5)
    ax.set_xlabel("Margin")
    ax.set_ylabel("Precision (Coverage x Precision in Coverage)")
    ax.set_title("Margin vs Precision")
    ax.set_xlim(0.0, max_margin)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def cascade_eval(records_by_method, stages):
    """Cascade: at each prompt, try stages in order; first stage whose margin >= threshold wins.

    stages: list of (method_name, margin_threshold). Last stage is treated as fallback (always wins).
    All methods must have the same number of records in the same order.
    Returns dict with hit_rate, per-stage counts, per-stage hit rates.
    """
    methods = [s[0] for s in stages]
    ns = {m: len(records_by_method[m]) for m in methods}
    n = ns[methods[0]]
    assert all(v == n for v in ns.values()), "record counts differ across methods"

    stage_count = [0] * len(stages)
    stage_hits = [0] * len(stages)
    total_hits = 0
    for i in range(n):
        for s_idx, (method, thr) in enumerate(stages):
            r = records_by_method[method][i]
            is_last = (s_idx == len(stages) - 1)
            if r["top1_minus_top2"] >= thr or is_last:
                stage_count[s_idx] += 1
                stage_hits[s_idx] += int(r["top1_correct"])
                total_hits += int(r["top1_correct"])
                break
    return {
        "n": n,
        "overall_hit_rate": total_hits / n,
        "per_stage": [
            {"method": m, "thr": t, "n": stage_count[i], "hit_rate": stage_hits[i] / stage_count[i] if stage_count[i] else 0.0}
            for i, (m, t) in enumerate(stages)
        ],
    }


def render_md(meta, method_results, method_to_curve, cascade_results, output_dir):
    L = []
    L.append("# Analysis Report")
    L.append("")
    L.append(f"- Config: **{meta['encoder']} + inst={meta['instruction']}**")
    L.append(f"- Date: {meta['date']}")
    L.append(f"- Eligible KCs: {meta['n_kcs_eligible']}, test prompts: {meta['n_test']}")
    L.append("")

    L.append("## Overall (per method)")
    L.append("")
    L.append("| Method | top-1 | top-3 | top-5 |")
    L.append("|---|---:|---:|---:|")
    for m, res in method_results.items():
        ov = res["overall"]
        L.append(f"| {m} | {ov['top-1']:.3f} | {ov['top-3']:.3f} | {ov['top-5']:.3f} |")
    L.append("")

    L.append("## Sample-count strata (top-1)")
    L.append("")
    strata_methods = list(method_results.keys())
    L.append("| Stratum | n_test | " + " | ".join(strata_methods) + " |")
    L.append("|---|---:|" + "|".join(["---:"] * len(strata_methods)) + "|")
    # collect strata from first method to get labels
    first = method_results[strata_methods[0]]["strata"]
    for i, row in enumerate(first):
        cells = [f"{method_results[m]['strata'][i]['top1']:.3f}" for m in strata_methods]
        L.append(f"| {row['stratum']} | {row['n_test']} | " + " | ".join(cells) + " |")
    L.append("")

    L.append("## Margin vs coverage")
    L.append("")
    L.append("(margin = top-1 cos - top-2 cos; coverage = fraction of predictions with margin >= threshold)")
    L.append("")
    L.append("![margin vs coverage](analysis_margin_coverage.png)")
    L.append("")
    L.append("## Margin vs top-1 hit rate")
    L.append("")
    L.append("![margin vs hit rate](analysis_margin_hit_rate.png)")
    L.append("")
    L.append("### Selected threshold points (coverage / top-1 hit rate)")
    L.append("")
    L.append("| Method | margin>=0.05 | margin>=0.10 | margin>=0.20 |")
    L.append("|---|---|---|---|")
    for m, curve in method_to_curve.items():
        def at_margin(thr):
            kept = [pt for pt in curve if pt["margin_threshold"] >= thr]
            if not kept:
                return (0.0, 0.0)
            last = kept[-1]
            return (last["coverage"], last["hit_rate"])
        c05, h05 = at_margin(0.05)
        c10, h10 = at_margin(0.10)
        c20, h20 = at_margin(0.20)
        L.append(f"| {m} | {c05:.2f} / {h05:.3f} | {c10:.2f} / {h10:.3f} | {c20:.2f} / {h20:.3f} |")
    L.append("")

    L.append("## Cascade evaluation")
    L.append("")
    L.append("(fallback chain: stricter stage first, accept if margin >= threshold; else next stage. last stage = unconditional fallback)")
    L.append("")
    L.append("| Cascade | overall top-1 hit rate | per-stage usage / hit rate |")
    L.append("|---|---:|---|")
    for name, res in cascade_results.items():
        stages_str = " ; ".join(
            f"{s['method']}@{s['thr']:.2f}: n={s['n']} ({s['n']/res['n']:.0%}), hit={s['hit_rate']:.3f}"
            for s in res["per_stage"]
        )
        L.append(f"| {name} | {res['overall_hit_rate']:.3f} | {stages_str} |")
    L.append("")
    L.append("Baselines (no cascade):")
    L.append("")
    L.append("| Method | top-1 hit rate |")
    L.append("|---|---:|")
    for m, res in method_results.items():
        L.append(f"| {m} | {res['overall']['top-1']:.3f} |")
    L.append("")

    L.append("## Per-KC accuracy (KNN_1 only, sorted by acc)")
    L.append("")
    if "knn_1" in method_results:
        kc_rows = method_results["knn_1"]["per_kc"]
        L.append("| KC | n_prompts | n_evals | acc | top wrong pred | n_wrong |")
        L.append("|---|---:|---:|---:|---|---:|")
        for r in sorted(kc_rows, key=lambda x: (x["acc"], -x["n_prompts"])):
            wrong = r["top_wrong_pred"] or "-"
            L.append(f"| {r['kc']} | {r['n_prompts']} | {r['n_evals']} | "
                     f"{r['acc']:.2f} | {wrong} | {r['top_wrong_n']} |")
        L.append("")

    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="Qwen3-Embedding-0.6B")
    ap.add_argument("--methods", nargs="+",
                    default=["knn_1", "knn_3", "knn_5", "knn_7",
                             "baseline", "median", "gms"],
                    choices=METHODS)
    ap.add_argument("--instruction", default="B", choices=list(INSTRUCTIONS.keys()))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-min", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--statics-dir", default=os.environ.get("STATICS_DIR"),
                    required="STATICS_DIR" not in os.environ,
                    help="Statics2011 derived dir with problems.jsonl + kc_list.csv "
                         "(env: STATICS_DIR)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    args = ap.parse_args()

    pair_weight, prompt_kcs, _ = load_statics(args.statics_dir)
    unique_prompts = sorted({p for (_, p) in pair_weight})
    print(f"loaded: {len(unique_prompts)} prompts")

    inst_text = INSTRUCTIONS[args.instruction] or None
    print(f"embedding with {args.encoder}, instruction={args.instruction!r}")
    prompt_emb = embed_prompts(args.encoder, unique_prompts, args.batch_size,
                               instruction=inst_text)

    method_results = {}
    method_to_curve = {}
    records_by_method = {}
    n_kcs_e = None
    n_test = None
    for method in args.methods:
        print(f"  [{method}]")
        records, eligible_kcs, kc_prompts = kfold_detailed(
            pair_weight, prompt_emb, prompt_kcs, method, unique_prompts,
            args.folds, args.seed, args.n_min,
        )
        n_kcs_e = len(eligible_kcs)
        n_test = len(records)
        ov = overall_metrics(records)
        print(f"    top-1={ov['top-1']:.3f}  top-3={ov['top-3']:.3f}")
        method_results[method] = {
            "overall": ov,
            "per_kc": per_kc_stats(records, eligible_kcs, kc_prompts),
            "strata": sample_count_strata(records, kc_prompts),
        }
        method_to_curve[method] = margin_hit_rate_curve(records)
        records_by_method[method] = records

    # Cascade evaluation
    cascades = [
        # within-KNN family (likely correlated)
        ("knn3@0.10 -> knn1", [("knn_3", 0.10), ("knn_1", 0.0)]),
        ("knn7@0.10 -> knn1", [("knn_7", 0.10), ("knn_1", 0.0)]),
        # mix paradigms (centroid vs per-prompt)
        ("baseline@0.10 -> knn1", [("baseline", 0.10), ("knn_1", 0.0)]),
        ("median@0.10 -> knn1", [("median", 0.10), ("knn_1", 0.0)]),
        ("gms@0.10 -> knn1", [("gms", 0.10), ("knn_1", 0.0)]),
        ("knn1@0.10 -> baseline", [("knn_1", 0.10), ("baseline", 0.0)]),
        ("knn1@0.10 -> median", [("knn_1", 0.10), ("median", 0.0)]),
        # 3-stage diverse
        ("baseline@0.10 -> knn3@0.05 -> knn1", [("baseline", 0.10), ("knn_3", 0.05), ("knn_1", 0.0)]),
        ("median@0.10 -> knn3@0.05 -> knn1", [("median", 0.10), ("knn_3", 0.05), ("knn_1", 0.0)]),
    ]
    cascade_results = {}
    for name, stages in cascades:
        if all(m in records_by_method for m, _ in stages):
            cascade_results[name] = cascade_eval(records_by_method, stages)

        out_jsonl = args.out_dir / f"analysis_detail_{method}.jsonl"
        out_jsonl.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )

    def _knn_sort_key(m):
        # knn_1 drawn last (on top); within same k, min before mean
        if m.startswith("knn_min_"):
            return (-int(m.split("_")[2]), 0)
        return (-int(m.split("_", 1)[1]), 1)
    knn_keys = sorted(
        [m for m in method_to_curve if m.startswith("knn_")],
        key=_knn_sort_key,
    )
    knn_curves = {m: method_to_curve[m] for m in knn_keys}
    mc_plot = args.out_dir / "analysis_margin_coverage.png"
    plot_margin_vs_coverage(knn_curves, mc_plot)
    print(f"wrote: {mc_plot}")
    mh_plot = args.out_dir / "analysis_margin_hit_rate.png"
    plot_margin_vs_hit_rate(knn_curves, mh_plot)
    print(f"wrote: {mh_plot}")
    mp_plot = args.out_dir / "analysis_margin_precision.png"
    plot_margin_vs_precision(knn_curves, mp_plot)
    print(f"wrote: {mp_plot}")

    meta = {
        "encoder": args.encoder, "instruction": args.instruction,
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_kcs_eligible": n_kcs_e, "n_test": n_test,
    }
    md = render_md(meta, method_results, method_to_curve, cascade_results, args.out_dir)
    report_path = args.out_dir / "analysis_report.log"
    report_path.write_text(md, encoding="utf-8")
    print(f"wrote: {report_path}")


if __name__ == "__main__":
    sys.exit(main() or 0)

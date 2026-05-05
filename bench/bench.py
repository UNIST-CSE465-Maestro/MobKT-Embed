#!/usr/bin/env python3
import argparse
import ast
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import v_measure_score

ROOT_DIR = Path(__file__).resolve().parent
MODELS = ROOT_DIR / "models"
DATASETS = ROOT_DIR / "datasets"
RESULTS = ROOT_DIR / "results"

CLUSTERING = {
    "arxiv-clustering-p2p",   "arxiv-clustering-s2s",
    "biorxiv-clustering-p2p", "biorxiv-clustering-s2s",
    "medrxiv-clustering-p2p", "medrxiv-clustering-s2s",
}

console = Console()


class EncodeStats:
    def __init__(self):
        self.encode_s = 0.0
        self.n = 0
        self.dim = None


def encode(model, texts, bs, st):
    t0 = time.perf_counter()
    emb = model.encode(
        texts,
        batch_size=bs,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    st.encode_s += time.perf_counter() - t0
    st.n += len(texts)
    if st.dim is None and len(emb):
        st.dim = int(emb.shape[-1])
    return emb


def cos_pair(e1, e2):
    return (e1 * e2).sum(-1)


def eval_sts(model, path, bs, st):
    rows = [json.loads(l) for l in gzip.open(path / "test.jsonl.gz", "rt")]
    s1 = [r["sentence1"] for r in rows]
    s2 = [r["sentence2"] for r in rows]
    gold = np.array([r["score"] for r in rows], dtype=float)
    all_emb = encode(model, s1 + s2, bs, st)
    e1, e2 = all_emb[:len(s1)], all_emb[len(s1):]
    cos = cos_pair(e1, e2)
    return {
        "n": len(gold),
        "spearman": float(spearmanr(cos, gold)[0]),  # type: ignore[arg-type]
        "pearson": float(pearsonr(cos, gold)[0]),  # type: ignore[arg-type]
    }


def stratified_subsample(sentences, labels, cap, seed=42):
    if len(sentences) <= cap:
        return sentences, labels
    rng = np.random.default_rng(seed)
    by_label = {}
    for i, lab in enumerate(labels):
        by_label.setdefault(lab, []).append(i)
    n_total = len(sentences)
    selected = []
    for lab, idx in by_label.items():
        n_sel = max(1, round(cap * len(idx) / n_total))
        n_sel = min(n_sel, len(idx))
        selected.extend(rng.choice(idx, size=n_sel, replace=False).tolist())
    if len(selected) > cap:
        selected = rng.choice(selected, size=cap, replace=False).tolist()
    selected.sort()
    return [sentences[i] for i in selected], [labels[i] for i in selected]


def eval_clustering(model, path, bs, st, cap_per_job=None):
    rows = [json.loads(l) for l in gzip.open(path / "test.jsonl.gz", "rt")]
    if isinstance(rows[0]["sentences"], list):
        # hierarchical: each row is a self-contained job; cap applies per job
        jobs = [(r["sentences"], r["labels"]) for r in rows]
        if cap_per_job:
            jobs = [stratified_subsample(s, l, cap_per_job) for s, l in jobs]
    else:
        # flat: all rows form a single job; cap intentionally not applied
        jobs = [([r["sentences"] for r in rows], [r["labels"] for r in rows])]

    all_sentences, bounds = [], [0]
    for sentences, _ in jobs:
        all_sentences.extend(sentences)
        bounds.append(len(all_sentences))
    all_emb = encode(model, all_sentences, bs, st)

    scores = []
    for i, (_, labels) in enumerate(jobs):
        emb = all_emb[bounds[i]:bounds[i + 1]]
        k = len(set(labels))
        km = MiniBatchKMeans(
            n_clusters=k, random_state=42, n_init=10, batch_size=1024
        )
        pred = km.fit_predict(emb)
        scores.append(v_measure_score(labels, pred))
    return {
        "n_sets": len(jobs),
        "v_measure_mean": float(np.mean(scores)),
        "v_measure_std": float(np.std(scores)),
    }


def _flatten(x):
    s = str(x)
    if s.startswith("[") and s.endswith("]"):
        try:
            v = ast.literal_eval(s)
            if isinstance(v, list):
                return " ".join(str(t) for t in v)
        except Exception:
            pass
    return s


def eval_asts_ei(model, path, bs, st):
    dfs = {
        sub: pd.read_csv(path / "data" / "orig" / f"asts_test_{sub}.csv")
        for sub in ["question", "options", "story"]
    }
    all_texts = []
    spans = {}
    for sub, df in dfs.items():
        s1 = [_flatten(v) for v in df["sample1"]]
        s2 = [_flatten(v) for v in df["sample2"]]
        a = len(all_texts); all_texts.extend(s1)
        b = len(all_texts); all_texts.extend(s2)
        c = len(all_texts)
        spans[sub] = (a, b, c, df["score"].astype(float).to_numpy())
    all_emb = encode(model, all_texts, bs, st)

    out = {}
    for sub, (a, b, c, gold) in spans.items():
        e1, e2 = all_emb[a:b], all_emb[b:c]
        cos = cos_pair(e1, e2)
        out[sub] = {
            "n": len(gold),
            "spearman": float(spearmanr(cos, gold)[0]),  # type: ignore[arg-type]
            "pearson": float(pearsonr(cos, gold)[0]),  # type: ignore[arg-type]
        }
    return out


def render(result, out_path):
    console.print(f"model: [bold cyan]{result['model']}[/]")
    console.print(f"dataset: [bold yellow]{result['dataset']}[/]")
    console.print()
    console.print(r"\[result]")

    config = [
        ("batch size", str(result["batch_size"]), ""),
        ("embedding dim", str(result["dim"]), ""),
    ]

    timing = [
        ("samples", str(result["n_encoded"]), ""),
        ("encoding time", f"{result['encode_seconds']:.2f}", "s"),
        ("throughput", f"{(result['encode_throughput'] or 0):.1f}", "samples/sec"),
    ]
    if result["dataset"] in CLUSTERING:
        clu = result["total_seconds"] - result["encode_seconds"]
        timing.append(("clustering time", f"{clu:.2f}", "s"))

    m = result["metrics"]
    if result["dataset"] in CLUSTERING:
        score = [
            ("v-measure (mean)", f"{m['v_measure_mean']:.4f}", ""),
            ("v-measure (std)", f"{m['v_measure_std']:.4f}", ""),
            ("subsets", str(m["n_sets"]), ""),
        ]
    elif result["dataset"] == "asts-ei":
        score = []
        for sub in ["question", "options", "story"]:
            score += [
                (f"spearman ({sub})", f"{m[sub]['spearman']:.4f}", ""),
                (f"pearson ({sub})", f"{m[sub]['pearson']:.4f}", ""),
                (f"examples ({sub})", str(m[sub]["n"]), ""),
            ]
    else:
        score = [
            ("spearman", f"{m['spearman']:.4f}", ""),
            ("pearson", f"{m['pearson']:.4f}", ""),
            ("test pairs", str(m["n"]), ""),
        ]

    for i, group in enumerate([config, timing, score]):
        if i > 0:
            console.print()
        lw = max(len(r[0]) for r in group)
        nw = max(len(r[1]) for r in group)
        for label, num, unit in group:
            tail = f" {unit}" if unit else ""
            console.print(f"{label:<{lw}}  {num:>{nw}}{tail}")

    console.print()
    console.print(f"saved to: [bold magenta]{out_path}[/]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cap-per-job", type=int, default=None,
                    help="cap stratified samples per clustering job")
    args = ap.parse_args()

    model_path = MODELS / args.model
    data_path = DATASETS / args.dataset
    out_path = RESULTS / f"{args.model}_{args.dataset}.json"

    if args.dataset in CLUSTERING:
        fn = lambda m, p, bs, st: eval_clustering(m, p, bs, st, cap_per_job=args.cap_per_job)
    elif args.dataset == "stsbenchmark-sts":
        fn = eval_sts
    elif args.dataset == "asts-ei":
        fn = eval_asts_ei
    else:
        raise SystemExit(f"unknown dataset: {args.dataset}")

    console.print(f"loading {model_path}")
    model = SentenceTransformer(str(model_path), trust_remote_code=True)
    console.print()

    st = EncodeStats()
    t0 = time.time()
    metrics = fn(model, data_path, args.batch_size, st)
    total_s = time.time() - t0

    result = {
        "model": args.model,
        "dataset": args.dataset,
        "batch_size": args.batch_size,
        "cap_per_job": args.cap_per_job,
        "dim": st.dim,
        "n_encoded": st.n,
        "encode_seconds": st.encode_s,
        "encode_throughput": (st.n / st.encode_s) if st.encode_s else None,
        "total_seconds": total_s,
        "metrics": metrics,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    render(result, out_path)


if __name__ == "__main__":
    main()

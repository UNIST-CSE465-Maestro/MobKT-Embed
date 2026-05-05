import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from rich.console import Console
from rich.progress import track
from scipy.special import softmax
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DATASETS = ROOT / "datasets"
CENTROIDS = ROOT / "centroids"
RESULTS = ROOT / "results"

console = Console()


def question_text(row):
    q = row["question"].strip()
    choices = row.get("choices") or []
    if choices:
        opts = "\n".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(choices))
        return f"{q}\n{opts}"
    return q


def encode_texts(model, texts, batch_size, show_progress=True):
    emb = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return emb


def build_centroids(encoder, topic_set, split, n_per_subject, batch_size, seed, device=None):
    model = SentenceTransformer(str(MODELS / encoder), trust_remote_code=True, device=device)
    ds = load_dataset(str(DATASETS / "mmlu"), "all", split=split)
    by_subject = {}
    for row in ds:
        by_subject.setdefault(row["subject"], []).append(row)
    subjects = sorted(by_subject.keys())
    rng = np.random.default_rng(seed)
    vectors = []
    for s in track(subjects, description="centroids"):
        rows = by_subject[s]
        if len(rows) > n_per_subject:
            idx = rng.choice(len(rows), size=n_per_subject, replace=False)
            rows = [rows[i] for i in idx]
        emb = encode_texts(model, [question_text(r) for r in rows], batch_size,
                           show_progress=False)
        c = emb.mean(axis=0)
        c = c / np.linalg.norm(c)
        vectors.append(c)
    centroids = np.stack(vectors)
    out = CENTROIDS / f"{encoder}_{topic_set}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        centroids=centroids,
        labels=np.array(subjects),
        encoder=encoder,
        topic_set=topic_set,
        split=split,
        n_per_subject=n_per_subject,
        seed=seed,
    )
    console.print(
        f"[green]centroids[/]: {out.name} "
        f"({len(subjects)} subjects, dim={centroids.shape[1]})"
    )
    return out


def make_source(source_id, split, n_per_subject, seed):
    ds = load_dataset(str(DATASETS / "mmlu"), "all", split=split)
    by_subject = {}
    for row in ds:
        by_subject.setdefault(row["subject"], []).append(row)
    subjects = sorted(by_subject.keys())
    rng = np.random.default_rng(seed)
    rows = []
    for s in subjects:
        cands = by_subject[s]
        if len(cands) > n_per_subject:
            idx = rng.choice(len(cands), size=n_per_subject, replace=False)
            cands = [cands[i] for i in idx]
        for r in cands:
            rows.append({"text": question_text(r), "label": s})
    out = DATASETS / f"source_{source_id}.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    console.print(
        f"[green]source[/]: {out.name} "
        f"({len(rows)} items, {len(subjects)} subjects)"
    )
    return out


def profile_source(encoder, topic_set, source_id, tau, batch_size, device=None):
    model = SentenceTransformer(str(MODELS / encoder), trust_remote_code=True, device=device)
    src = DATASETS / f"source_{source_id}.jsonl"
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    texts = [r["text"] for r in rows]
    gt = [r["label"] for r in rows]

    npz = np.load(CENTROIDS / f"{encoder}_{topic_set}.npz", allow_pickle=True)
    centroids = npz["centroids"]
    labels = list(npz["labels"])

    emb = encode_texts(model, texts, batch_size)
    cos = emb @ centroids.T
    top1_idx = cos.argmax(axis=1)
    pred = [labels[i] for i in top1_idx]
    correct = sum(p == g for p, g in zip(pred, gt))
    acc = correct / len(rows)
    probs = softmax(cos / tau, axis=1)

    sample_idx = np.linspace(0, len(rows) - 1, min(20, len(rows))).astype(int)
    samples = []
    for i in sample_idx:
        topk = np.argsort(probs[i])[::-1][:5]
        samples.append({
            "idx": int(i),
            "text": texts[i][:160],
            "gt": gt[i],
            "top1": pred[i],
            "correct": pred[i] == gt[i],
            "top5": [(labels[j], float(probs[i, j])) for j in topk],
        })

    by_label = {}
    for g, p in zip(gt, pred):
        by_label.setdefault(g, [0, 0])
        by_label[g][0] += int(g == p)
        by_label[g][1] += 1
    per_label = {k: v[0] / v[1] for k, v in sorted(by_label.items())}

    out = RESULTS / f"{encoder}_{topic_set}_{source_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "encoder": encoder,
        "topic_set": topic_set,
        "source_id": source_id,
        "tau": tau,
        "n": len(rows),
        "n_subjects": len(set(gt)),
        "top1_accuracy": acc,
        "per_label_accuracy": per_label,
        "samples": samples,
    }, indent=2))
    console.print(
        f"[bold cyan]top-1 accuracy: {acc:.4f}[/] ({correct}/{len(rows)})"
    )
    console.print(f"saved: [magenta]{out.name}[/]")
    return acc


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    b = sub.add_parser("build")
    b.add_argument("--encoder", required=True)
    b.add_argument("--topic-set", default="mmlu-all")
    b.add_argument("--split", default="validation")
    b.add_argument("--n-per-subject", type=int, default=20)
    b.add_argument("--batch-size", type=int, default=32)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--device", default=None)

    m = sub.add_parser("make")
    m.add_argument("--source-id", default="mmlu-test")
    m.add_argument("--split", default="test")
    m.add_argument("--n-per-subject", type=int, default=20)
    m.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("profile")
    p.add_argument("--encoder", required=True)
    p.add_argument("--topic-set", default="mmlu-all")
    p.add_argument("--source-id", default="mmlu-test")
    p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default=None)

    args = ap.parse_args()

    if args.mode == "build":
        build_centroids(args.encoder, args.topic_set, args.split,
                        args.n_per_subject, args.batch_size, args.seed,
                        device=args.device)
    elif args.mode == "make":
        make_source(args.source_id, args.split, args.n_per_subject, args.seed)
    elif args.mode == "profile":
        profile_source(args.encoder, args.topic_set, args.source_id,
                       args.tau, args.batch_size, device=args.device)


if __name__ == "__main__":
    main()

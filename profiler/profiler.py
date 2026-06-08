"""Concept Profiler: Statics2011 F2011 KC scoring + sentence profiling.

Two subcommands:
    build  - build from Statics2011 problems.jsonl. method: centroid or knn_1.
    run    - profile a sentence jsonl against the built index (mode auto-detected).
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from rich.console import Console
from rich.progress import track
from scipy.special import softmax
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
CENTROIDS = ROOT / "centroids"

console = Console()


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


def _make_prompt_prefix(encoder, instruction):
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


def _apply_instruction(encoder, prompts, instruction):
    prefix = _make_prompt_prefix(encoder, instruction)
    if not prefix:
        return list(prompts)
    return [prefix + p for p in prompts]


def _load_pairs(statics_dir):
    statics_dir = Path(statics_dir).expanduser().resolve()
    problems_path = statics_dir / "problems.jsonl"
    kc_list_path = statics_dir / "kc_list.csv"

    f2011_defined = set()
    with kc_list_path.open() as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split(",")
            if parts[0] == "F2011":
                f2011_defined.add(parts[2])

    pair_weight = {}
    for line in problems_path.read_text().splitlines():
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
    return pair_weight, f2011_defined


def build(encoder, topic_set, statics_dir, batch_size, instruction, method, device=None):
    pair_weight, f2011_defined = _load_pairs(statics_dir)
    used_kcs = sorted({kc for (kc, _) in pair_weight})
    cold_start = sorted(f2011_defined - set(used_kcs))
    unique_prompts = sorted({p for (_, p) in pair_weight})
    prompt_idx = {p: i for i, p in enumerate(unique_prompts)}

    console.print(
        f"F2011 defined: {len(f2011_defined)}, used: {len(used_kcs)}, "
        f"cold-start (excluded): {len(cold_start)}, unique prompts: {len(unique_prompts)}"
    )

    model = SentenceTransformer(str(MODELS / encoder), trust_remote_code=True, device=device)
    texts = _apply_instruction(encoder, unique_prompts, instruction)
    prompt_emb = encode_texts(model, texts, batch_size)
    dim = prompt_emb.shape[1]

    # collect per-KC prompt list
    by_kc = defaultdict(list)
    for (kc, prompt), w in pair_weight.items():
        by_kc[kc].append((prompt, w))
    per_kc_n_unique = np.array([len(by_kc[kc]) for kc in used_kcs])
    per_kc_weight = np.array([sum(w for _, w in by_kc[kc]) for kc in used_kcs])

    out = CENTROIDS / f"{encoder}_{topic_set}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)

    common = dict(
        labels=np.array(used_kcs),
        encoder=encoder,
        topic_set=topic_set,
        source="statics2011",
        kc_model="F2011",
        cold_start_kcs=np.array(cold_start),
        per_kc_n_unique=per_kc_n_unique,
        per_kc_weight=per_kc_weight,
        instruction=(instruction or ""),
        method=method,
    )

    if method == "centroid":
        centroids = np.zeros((len(used_kcs), dim), dtype=np.float32)
        for i, kc in enumerate(track(used_kcs, description="centroids")):
            items = by_kc[kc]
            ws = np.array([w for _, w in items], dtype=np.float32)
            vs = np.stack([prompt_emb[prompt_idx[p]] for p, _ in items])
            c = (ws[:, None] * vs).sum(axis=0) / ws.sum()
            c = c / np.linalg.norm(c)
            centroids[i] = c
        np.savez(out, mode="centroid", centroids=centroids, **common)
        kind = f"{len(used_kcs)} centroids"
    elif method == "knn_1":
        prompt_kc_mask = np.zeros((len(used_kcs), len(unique_prompts)), dtype=bool)
        for ki, kc in enumerate(used_kcs):
            for p, _ in by_kc[kc]:
                prompt_kc_mask[ki, prompt_idx[p]] = True
        np.savez(out, mode="knn", prompt_emb=prompt_emb,
                 prompt_kc_mask=prompt_kc_mask, **common)
        kind = f"{len(used_kcs)} KCs over {len(unique_prompts)} prompts"
    else:
        raise ValueError(f"unknown method: {method}")

    n_low = int((per_kc_n_unique < 3).sum())
    n_one = int((per_kc_n_unique == 1).sum())
    console.print(
        f"[green]{method}[/]: {out.name} "
        f"({kind}, dim={dim}, <3 prompts: {n_low}, =1 prompt: {n_one})"
    )
    if instruction:
        console.print(f"[dim]instruction:[/] {instruction}")
    return out


def _knn_scores(query_emb, prompt_emb, prompt_kc_mask):
    """Per-KC score = max cosine to KC's training prompts."""
    cos = query_emb @ prompt_emb.T  # (n_q, n_train)
    n_q = cos.shape[0]
    n_kcs = prompt_kc_mask.shape[0]
    scores = np.full((n_q, n_kcs), -np.inf, dtype=np.float32)
    for ki in range(n_kcs):
        m = prompt_kc_mask[ki]
        if m.any():
            scores[:, ki] = cos[:, m].max(axis=1)
    return scores


def run(encoder, topic_set, input_path, output_path, tau, field, top_k,
        batch_size, instruction, device=None):
    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()

    rows = [json.loads(l) for l in input_path.read_text().splitlines() if l.strip()]
    raw_texts = [r[field] for r in rows]

    npz = np.load(CENTROIDS / f"{encoder}_{topic_set}.npz", allow_pickle=True)
    labels = list(npz["labels"])
    mode = str(npz["mode"]) if "mode" in npz.files else "centroid"
    stored_instr = str(npz["instruction"]) if "instruction" in npz.files else ""

    if instruction is None and stored_instr:
        instruction = stored_instr
        console.print(f"[dim]using build-time instruction:[/] {instruction}")
    elif instruction and stored_instr and instruction != stored_instr:
        console.print(
            f"[yellow]warning:[/] instruction differs from build-time. "
            f"index was built with: {stored_instr[:60]!r}"
        )

    model = SentenceTransformer(str(MODELS / encoder), trust_remote_code=True, device=device)
    texts = _apply_instruction(encoder, raw_texts, instruction)
    emb = encode_texts(model, texts, batch_size)

    if mode == "knn":
        scores = _knn_scores(emb, npz["prompt_emb"], npz["prompt_kc_mask"])
    elif mode == "centroid":
        scores = emb @ npz["centroids"].T
    else:
        raise ValueError(f"unknown mode in npz: {mode}")

    probs = softmax(scores / tau, axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            order = np.argsort(probs[i])[::-1][:top_k]
            r["profile"] = {
                "mode": mode,
                "top": [(labels[j], float(probs[i, j])) for j in order],
                "top1_score": float(scores[i, order[0]]),
                "top1_minus_top2_score": float(scores[i, order[0]] - scores[i, order[1]])
                                          if len(order) > 1 else 0.0,
                "entropy": float(-(probs[i] * np.log(np.clip(probs[i], 1e-12, 1.0))).sum()),
            }
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    console.print(
        f"[green]profiled[/] {len(rows)} sentences (mode={mode}, "
        f"field={field}, tau={tau}, top_k={top_k}) -> "
        f"[magenta]{output_path.name}[/]"
    )


def main():
    ap = argparse.ArgumentParser(description="Concept Profiler (Statics2011 F2011 KC)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build index from Statics2011 problems")
    b.add_argument("--encoder", required=True)
    b.add_argument("--topic-set", default="statics2011-f2011")
    b.add_argument("--statics-dir", default=os.environ.get("STATICS_DIR"),
                   required="STATICS_DIR" not in os.environ,
                   help="Statics2011 derived dir with problems.jsonl + kc_list.csv "
                        "(env: STATICS_DIR)")
    b.add_argument("--method", choices=["centroid", "knn_1"], default="centroid",
                   help="centroid: per-KC weighted mean; knn_1: store all prompts, score=max cos")
    b.add_argument("--instruction", default=None,
                   help="task instruction (recorded in npz; query side should use same)")
    b.add_argument("--batch-size", type=int, default=32)
    b.add_argument("--device", default=None)

    r = sub.add_parser("run", help="profile a sentence jsonl against the index")
    r.add_argument("--encoder", required=True)
    r.add_argument("--topic-set", default="statics2011-f2011")
    r.add_argument("--input", required=True, help="sentence jsonl path")
    r.add_argument("--output", required=True, help="output profile jsonl path")
    r.add_argument("--field", choices=["sentence", "prefixed"], default="sentence")
    r.add_argument("--instruction", default=None,
                   help="task instruction (defaults to index's build-time instruction)")
    r.add_argument("--tau", type=float, default=0.03)
    r.add_argument("--top-k", type=int, default=5)
    r.add_argument("--batch-size", type=int, default=32)
    r.add_argument("--device", default=None)

    args = ap.parse_args()

    if args.cmd == "build":
        build(args.encoder, args.topic_set, args.statics_dir,
              args.batch_size, args.instruction, args.method, device=args.device)
    elif args.cmd == "run":
        run(args.encoder, args.topic_set, args.input, args.output,
            args.tau, args.field, args.top_k, args.batch_size,
            args.instruction, device=args.device)


if __name__ == "__main__":
    main()

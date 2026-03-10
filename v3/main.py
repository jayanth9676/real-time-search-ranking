"""
main.py — SwiggyRanker v1.0 CLI
Usage:
    python main.py train    [--epochs 25] [--batch_size 64] [--output_dir output]
    python main.py index    [--checkpoint output/best_model.pt] [--output_dir output]
    python main.py eval     [--checkpoint output/best_model.pt] [--index output/entity_index.npz]
    python main.py demo     [--checkpoint output/best_model.pt] [--index output/entity_index.npz]
    python main.py benchmark
    python main.py all      (train → index → eval → demo — single command)

Each command is self-contained and idempotent.
"""

import os
import sys
import argparse
import json
import time

# ─── Bootstrap: ensure src package is importable ───────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import torch


def print_header():
    print("""
=================================================================
  SwiggyRanker v1.0
  Real-Time Search Ranking | <1M params | <5MB | <100ms CPU
=================================================================
""")


DATA_PATH = os.path.join(ROOT, "data.json")


# ──────────────────────────────────────────────────────────────────────────────
# Command: train
# ──────────────────────────────────────────────────────────────────────────────

def cmd_train(args):
    from src.train import run_training

    print_header()
    print(f"[TRAIN] Starting training pipeline...")
    print(f"  Seed data:    {DATA_PATH}")
    print(f"  Output dir:   {args.output_dir}")
    print(f"  Epochs:       {args.epochs}")
    print(f"  Batch size:   {args.batch_size}")
    t0 = time.time()

    best_model, gen = run_training(
        seed_path=DATA_PATH,
        output_dir=args.output_dir,
        warmup_epochs=args.warmup_epochs,
        total_epochs=args.epochs,
        batch_size=args.batch_size,
        aug_multiplier=args.aug_multiplier,
        num_negatives=args.num_negatives,
    )

    elapsed = time.time() - t0
    print(f"\n[TRAIN] Done in {elapsed/60:.1f} min")
    return best_model, gen


# ──────────────────────────────────────────────────────────────────────────────
# Command: index
# ──────────────────────────────────────────────────────────────────────────────

def cmd_index(args, model=None):
    from src.train   import load_checkpoint
    from src.indexer import EmbeddingIndex
    from src.data    import ENTITY_CATALOG

    print(f"[INDEX] Building entity embedding index...")

    if model is None:
        model, epoch, metrics = load_checkpoint(args.checkpoint)
        print(f"  Loaded checkpoint from epoch {epoch}  (Recall@5={metrics.get('recall5',0):.4f})")

    idx = EmbeddingIndex()
    idx.build(model, ENTITY_CATALOG)

    index_path = os.path.join(args.output_dir, "entity_index.npz")
    idx.save(index_path)
    print(f"[INDEX] Done. Saved {index_path}")
    return idx


# ──────────────────────────────────────────────────────────────────────────────
# Command: eval
# ──────────────────────────────────────────────────────────────────────────────

def cmd_eval(args, model=None, index=None):
    from src.train    import load_checkpoint
    from src.indexer  import EmbeddingIndex
    from src.ranker   import SwiggyRanker
    from src.evaluate import Evaluator
    from src.data     import ENTITY_CATALOG

    print(f"[EVAL] Running evaluation suite...")

    if model is None:
        model, epoch, _ = load_checkpoint(args.checkpoint)
        print(f"  Loaded model checkpoint: epoch {epoch}")
    if index is None:
        index_path = getattr(args, "index", None) or os.path.join(args.output_dir, "entity_index.npz")
        index = EmbeddingIndex.load(index_path)
        print(f"  Loaded index: {len(index.entities)} entities")

    ranker    = SwiggyRanker(model, index, ENTITY_CATALOG)
    evaluator = Evaluator(ranker, ENTITY_CATALOG, seed_path=DATA_PATH)

    print("\n─── Overall Metrics ───")
    results = evaluator.evaluate_all(verbose=True)

    print("\n─── Task A: Restaurant Matching ───")
    task_a = evaluator.evaluate_task_a(n_restaurants=len([e for e in ENTITY_CATALOG if e.startswith("[REST]")]))
    hits_a = [v["recall@5"] for v in task_a.values()]
    print(f"  Recall@5 on restaurant queries: {sum(hits_a)/max(len(hits_a),1):.4f} ({int(sum(hits_a))}/{len(hits_a)})")

    print("\n─── Task C: Typo Tolerance ───")
    task_c = evaluator.evaluate_task_c()
    for q, r in task_c.items():
        status = "✅" if r["recall@5"] == 1.0 else "❌"
        print(f"  {status} '{q}' → {r['got'][0] if r['got'] else '(none)'}")
    hits_c = [v["recall@5"] for v in task_c.values()]
    print(f"  Recall@5 typo queries: {sum(hits_c)/max(len(hits_c),1):.4f} ({int(sum(hits_c))}/{len(hits_c)})")

    print("\n─── Latency Benchmark (500 items, 100 runs) ───")
    lat = evaluator.benchmark_latency(n_items=min(500, len(ENTITY_CATALOG)), n_repeats=100)
    constraint_icon = "✅" if lat["constraint_pass"] else "⚠️"
    print(f"  Mean:   {lat['mean_ms']:.3f} ms")
    print(f"  p50:    {lat['p50_ms']:.3f} ms")
    print(f"  p95:    {lat['p95_ms']:.3f} ms  {constraint_icon} (<100ms constraint: {'PASS' if lat['constraint_pass'] else 'FAIL'})")
    print(f"  p99:    {lat['p99_ms']:.3f} ms")

    from src.model import MODEL_VERSION
    from src.data  import ENTITY_CATALOG as CAT
    model.eval()
    n_params = model.count_parameters()
    size_mb  = model.model_size_mb()
    print(f"\n─── Model Stats ───")
    print(f"  Parameters: {n_params:,}  (limit: 10,000,000)")
    print(f"  Model size: {size_mb:.2f} MB  (limit: 20 MB)")
    print(f"  Version:    {MODEL_VERSION}")

    # Save results JSON
    results["latency"] = lat
    results["model_stats"] = {"params": n_params, "size_mb": round(size_mb, 3)}
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[EVAL] Results saved to {out_path}")
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Command: demo
# ──────────────────────────────────────────────────────────────────────────────

def cmd_demo(args, model=None, index=None):
    from src.train    import load_checkpoint
    from src.indexer  import EmbeddingIndex
    from src.ranker   import SwiggyRanker
    from src.evaluate import run_qualitative_demo
    from src.data     import ENTITY_CATALOG

    if model is None:
        model, _, _ = load_checkpoint(args.checkpoint)
    if index is None:
        index_path = getattr(args, "index", None) or os.path.join(args.output_dir, "entity_index.npz")
        index = EmbeddingIndex.load(index_path)

    ranker = SwiggyRanker(model, index, ENTITY_CATALOG)
    run_qualitative_demo(ranker)

    # Interactive mode
    if getattr(args, "interactive", False):
        print("\nInteractive mode — enter queries (Ctrl+C to exit):")
        while True:
            try:
                q = input("\n  Query > ").strip()
                if not q:
                    continue
                results = ranker.rank(q, top_k=5)
                for r in results:
                    print(f"  [{r['rank']}] {r['score']:.4f}  {r['entity']}")
            except (KeyboardInterrupt, EOFError):
                break


# ──────────────────────────────────────────────────────────────────────────────
# Command: benchmark
# ──────────────────────────────────────────────────────────────────────────────

def cmd_benchmark(args):
    from src.train    import load_checkpoint
    from src.indexer  import EmbeddingIndex
    from src.ranker   import SwiggyRanker
    from src.evaluate import Evaluator
    from src.data     import ENTITY_CATALOG

    model, epoch, _ = load_checkpoint(args.checkpoint)
    index = EmbeddingIndex.load(args.index or os.path.join(args.output_dir, "entity_index.npz"))
    ranker = SwiggyRanker(model, index, ENTITY_CATALOG)
    ev = Evaluator(ranker, ENTITY_CATALOG, seed_path=DATA_PATH)

    print(f"[BENCHMARK] Scoring {min(500, len(ENTITY_CATALOG))} items × 100 runs...")
    lat = ev.benchmark_latency(n_items=min(500, len(ENTITY_CATALOG)), n_repeats=100)
    print(json.dumps(lat, indent=2))


# ──────────────────────────────────────────────────────────────────────────────
# Command: all (pipeline)
# ──────────────────────────────────────────────────────────────────────────────

def cmd_all(args):
    print_header()
    model, gen = cmd_train(args)

    # Reuse model object — no reload needed
    from src.indexer  import EmbeddingIndex
    from src.data     import ENTITY_CATALOG

    print("\n[INDEX] Building index from trained model...")
    idx = EmbeddingIndex()
    idx.build(model, ENTITY_CATALOG)
    os.makedirs(args.output_dir, exist_ok=True)
    idx.save(os.path.join(args.output_dir, "entity_index.npz"))

    cmd_eval(args, model=model, index=idx)
    cmd_demo(args, model=model, index=idx)


# ──────────────────────────────────────────────────────────────────────────────
# Argument parser
# ──────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SwiggyRanker v1.0 — Real-Time Search Ranking",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--output_dir",  default="output",              help="Directory for checkpoints and index")
    shared.add_argument("--checkpoint",  default="output/best_model.pt",help="Path to model checkpoint")
    shared.add_argument("--index",       default=None,                  help="Path to entity index .npz")

    # train
    tr = sub.add_parser("train", parents=[shared])
    tr.add_argument("--epochs",         type=int, default=25)
    tr.add_argument("--warmup_epochs",  type=int, default=8)
    tr.add_argument("--batch_size",     type=int, default=64)
    tr.add_argument("--aug_multiplier", type=int, default=6)
    tr.add_argument("--num_negatives",  type=int, default=7)

    # index
    sub.add_parser("index", parents=[shared])

    # eval
    sub.add_parser("eval", parents=[shared])

    # demo
    dm = sub.add_parser("demo", parents=[shared])
    dm.add_argument("--interactive", action="store_true")

    # benchmark
    sub.add_parser("benchmark", parents=[shared])

    # all
    al = sub.add_parser("all", parents=[shared])
    al.add_argument("--epochs",         type=int, default=25)
    al.add_argument("--warmup_epochs",  type=int, default=8)
    al.add_argument("--batch_size",     type=int, default=64)
    al.add_argument("--aug_multiplier", type=int, default=6)
    al.add_argument("--num_negatives",  type=int, default=7)

    return p


if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()

    dispatch = {
        "train":     cmd_train,
        "index":     cmd_index,
        "eval":      cmd_eval,
        "demo":      cmd_demo,
        "benchmark": cmd_benchmark,
        "all":       cmd_all,
    }
    dispatch[args.command](args)

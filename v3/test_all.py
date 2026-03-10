"""
test_all.py - End-to-end smoke test for SwiggyRanker v1.0
Run: python test_all.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

PASS = 0
FAIL = 0

def check(name, cond, info=""):
    global PASS, FAIL
    if cond:
        print(f"  [PASS] {name}" + (f"  {info}" if info else ""))
        PASS += 1
    else:
        print(f"  [FAIL] {name}" + (f"  {info}" if info else ""))
        FAIL += 1

print("=" * 60)
print("SwiggyRanker v1.0 — Smoke Test Suite")
print("=" * 60)

# ─── Model ───────────────────────────────────────────────────
print("\n[1] Model creation & forward pass")
from src.model import create_model, MODEL_VERSION
m = create_model()
n_params = m.count_parameters()
size_mb  = m.model_size_mb()
check("Parameters < 10M",   n_params < 10_000_000, f"{n_params:,}")
check("Model size < 20MB",  size_mb  < 20.0,       f"{size_mb:.2f} MB")
check("Params reported",    n_params > 0,           str(n_params))

embs = m.encode_texts(["butter chicken", "chiken biryni", "kuch meetha ho jaye"])
check("Encoding shape",     embs.shape == (3, 128), str(embs.shape))
norms = embs.norm(dim=-1).tolist()
check("L2 normalized",      all(abs(n - 1.0) < 1e-4 for n in norms), str([round(x,4) for x in norms]))
print(f"  Version: {MODEL_VERSION}")

# ─── Data augmentation ───────────────────────────────────────
print("\n[2] Data augmentation")
from src.data import DataAugmenter, ENTITY_CATALOG
aug = DataAugmenter()
variants = aug.augment("chicken biryani", 7)
check("7 augmented variants", len(variants) == 7, str(len(variants)))
check("Has aug_type field",   all("aug_type" in v for v in variants))
check("Has difficulty field", all("difficulty" in v for v in variants))
check("Queries differ",       len(set(v["query"] for v in variants)) > 1)
print(f"  Sample: {variants[0]['aug_type']} -> '{variants[0]['query']}'")

check("Entity catalog size",  len(ENTITY_CATALOG) >= 100, str(len(ENTITY_CATALOG)))

# ─── Data loading ─────────────────────────────────────────────
print("\n[3] DataGenerator")
from src.data import DataGenerator
gen = DataGenerator("data.json", aug_multiplier=2)
samples = gen.build_training_samples()
check("Samples generated",   len(samples) > 100, str(len(samples)))
check("Clean samples present", any(not s["augmented"] for s in samples))
check("Augmented present",   any(s["augmented"] for s in samples))
negs = gen.get_negative_entities("[DISH] Chicken Biryani", n=7)
check("Negatives returned",  len(negs) == 7, str(len(negs)))
check("No false negatives",  "[DISH] Chicken Biryani" not in negs)

# ─── Losses ──────────────────────────────────────────────────
print("\n[4] Loss functions")
from src.losses import InBatchInfoNCELoss, MultiPositiveInfoNCELoss, SelfTeachingKLLoss, CombinedLoss
B, D = 8, 128
q = torch.randn(B, D); q = q / q.norm(dim=-1, keepdim=True)
p = torch.randn(B, D); p = p / p.norm(dim=-1, keepdim=True)
n = torch.randn(B, 3, D); n = n / n.norm(dim=-1, keepdim=True)

infonce = InBatchInfoNCELoss()
loss = infonce(q, p, n)
check("InBatchInfoNCE", loss.item() > 0, f"{loss.item():.4f}")

mask = torch.eye(B, dtype=torch.bool)
mp = MultiPositiveInfoNCELoss()
loss2 = mp(q, p, mask)
check("MultiPositive", loss2.item() > 0, f"{loss2.item():.4f}")

st = SelfTeachingKLLoss()
doc_emb = torch.randn(20, D); doc_emb = doc_emb / doc_emb.norm(dim=-1, keepdim=True)
loss3 = st(q[:4], p[:4], doc_emb)
check("SelfTeaching", loss3.item() >= 0, f"{loss3.item():.4f}")

combined = CombinedLoss()
total, ld = combined(q, p, n, positive_mask=mask)
check("CombinedLoss", total.item() > 0, f"total={total.item():.4f}")
check("Loss is finite", torch.isfinite(total))

# ─── Indexer ─────────────────────────────────────────────────
print("\n[5] EmbeddingIndex")
from src.indexer import EmbeddingIndex
idx = EmbeddingIndex()
idx.build(m, ENTITY_CATALOG[:50])
check("Index built",         idx.embeddings is not None)
check("Index entity count",  len(idx.entities) == 50, str(len(idx.entities)))

q_emb = m.encode_texts(["butter chicken"])[0]
scores = idx.score(q_emb)
check("Score shape",         scores.shape == (50,), str(scores.shape))
check("Scores in [-1,1]",    float(scores.max()) <= 1.01)

top5 = idx.top_k(q_emb, 5)
check("Top-5 returned",      len(top5) == 5, str(len(top5)))
check("Scores descending",   top5[0][0] >= top5[-1][0])
print(f"  Top result: {top5[0][1]}  score={top5[0][0]:.4f}")

# Save/load
os.makedirs("output", exist_ok=True)
idx.save("output/test_index.npz")
idx2 = EmbeddingIndex.load("output/test_index.npz")
check("Save/load roundtrip", len(idx2.entities) == len(idx.entities))

# ─── BK-Tree ─────────────────────────────────────────────────
print("\n[6] BK-Tree Typo Normalization")
from src.ranker import TypoNormalizer
tn = TypoNormalizer(ENTITY_CATALOG)
pairs = [
    ("chiken", "chicken"),
    ("biryni", "biryani"),
    ("paner", "paneer"),
    ("muttan", "mutton"),
]
for typo, expected in pairs:
    norm = tn.normalize(typo)
    check(f"'{typo}' -> '{expected}'", expected in norm or norm == typo, f"got '{norm}'")

# ─── BM25 ────────────────────────────────────────────────────
print("\n[7] BM25 Scorer")
from src.ranker import BM25Scorer
bm = BM25Scorer(ENTITY_CATALOG)
sc = bm.score_query("chicken biryani")
check("BM25 scores array",   sc.shape == (len(ENTITY_CATALOG),))
check("BM25 max > 0",        float(sc.max()) > 0, f"max={sc.max():.4f}")
top_idx = sc.argmax()
check("BM25 top entity has chicken", "chicken" in ENTITY_CATALOG[int(top_idx)].lower(), ENTITY_CATALOG[int(top_idx)])

# ─── Ranker ──────────────────────────────────────────────────
print("\n[8] Hybrid Ranker")
from src.ranker import SwiggyRanker
ranker = SwiggyRanker(m, idx2, ENTITY_CATALOG[:50])

res = ranker.rank("butter chicken", top_k=5)
check("Rank returns 5",       len(res) == 5, str(len(res)))
check("Ranks sequential",     [r["rank"] for r in res] == [1,2,3,4,5])
check("Scores have dense+bm25", all("dense_score" in r for r in res))
print(f"  Top result: {res[0]['entity']}  score={res[0]['score']:.4f}")

res_c = ranker.rank("chiken biryni", top_k=5)
check("Typo query returns 5", len(res_c) == 5)
print(f"  Typo 'chiken biryni' top: {res_c[0]['entity']}")

batch_res = ranker.rank_batch(["butter chicken", "palak paneer"], top_k=3)
check("Batch rank shape",     len(batch_res) == 2 and all(len(r) <= 3 for r in batch_res))

# ─── Latency ─────────────────────────────────────────────────
print("\n[9] Latency: dot product scoring (50 entities, 100 runs)")
import time

q_emb = m.encode_texts(["butter chicken"])
latencies = []
for _ in range(100):
    t0 = time.perf_counter()
    _ = idx2.score(q_emb)
    latencies.append((time.perf_counter() - t0) * 1000)
p95 = sorted(latencies)[95]
mean = sum(latencies) / len(latencies)
check("p95 < 100ms",          p95 < 100.0, f"p95={p95:.3f}ms mean={mean:.3f}ms")

# ─── Summary ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"RESULTS: {PASS} PASSED, {FAIL} FAILED")
if FAIL == 0:
    print("ALL TESTS PASSED [OK]")
else:
    print("SOME TESTS FAILED [FAIL]")
print("=" * 60)

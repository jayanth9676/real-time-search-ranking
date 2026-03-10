"""Verify all SOTA improvements work correctly."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

print("=" * 50)
print("VERIFICATION: SOTA Improvements")
print("=" * 50)

# 1. Test loss functions
print("\n[1] Testing Loss Functions...")
from models.losses import create_loss, SOTALoss, InBatchInfoNCELoss, MultiPositiveInfoNCELoss, SelfTeachingKLLoss

loss = create_loss(temperature=0.05, loss_type='sota')
assert isinstance(loss, SOTALoss), "Loss should be SOTALoss"
print(f"  SOTALoss created with temperature=0.05")

# In-batch InfoNCE
ib_loss = InBatchInfoNCELoss(temperature=0.05)
q = torch.randn(8, 128)
p = torch.randn(8, 128)
n = torch.randn(8, 4, 128)
l = ib_loss(q, p, n)
print(f"  InBatchInfoNCE loss: {l.item():.4f}")
assert l.item() > 0, "Loss should be positive"

# Multi-positive
mp_loss = MultiPositiveInfoNCELoss(temperature=0.05)
mask = torch.eye(8, dtype=torch.bool)
mask[0, 1] = True; mask[1, 0] = True  # Items 0 and 1 share entity
l_mp = mp_loss(q, p, n, positive_mask=mask)
print(f"  MultiPositive loss: {l_mp.item():.4f}")

# Self-teaching KL
st_loss = SelfTeachingKLLoss(temperature=0.05)
clean = torch.randn(4, 128)
noisy = torch.randn(4, 128)
cands = torch.randn(8, 128)
l_st = st_loss(clean, noisy, cands)
print(f"  SelfTeaching KL loss: {l_st.item():.4f}")

# Combined SOTA loss
total_loss, loss_dict = loss(q, p, n, positive_mask=mask, clean_query_emb=clean, noisy_query_emb=noisy)
print(f"  SOTALoss total: {total_loss.item():.4f}")
print(f"  Components: {list(loss_dict.keys())}")
print("  [PASS] All loss functions work")

# 2. Test model
print("\n[2] Testing SOTA Encoder...")
from models.sota_encoder import create_sota_model

model = create_sota_model()
params = model.get_num_params()
print(f"  Parameters: {params:,}")
assert params < 5_000_000, f"Too many params: {params}"

# Test single-hash forward (backward compat)
batch = {
    'query_trigram_ids': torch.randint(0, 20000, (4, 30)),
    'query_char_ids': torch.randint(0, 64, (4, 50)),
    'positive_trigram_ids': torch.randint(0, 20000, (4, 30)),
    'positive_char_ids': torch.randint(0, 64, (4, 50)),
    'negative_trigram_ids': torch.randint(0, 20000, (4, 3, 30)),
    'negative_char_ids': torch.randint(0, 64, (4, 3, 50)),
}
model.eval()
with torch.no_grad():
    outputs = model(batch)
print(f"  Query emb: {outputs['query_embeddings'].shape}")
print(f"  Positive emb: {outputs['positive_embeddings'].shape}")
print(f"  Negative emb: {outputs['negative_embeddings'].shape}")
assert outputs['query_embeddings'].shape == (4, 128)

# Test multi-hash forward
batch_mh = {
    'query_trigram_ids': torch.randint(0, 20000, (4, 3, 30)),  # 3 hashes
    'query_char_ids': torch.randint(0, 64, (4, 50)),
    'positive_trigram_ids': torch.randint(0, 20000, (4, 3, 30)),
    'positive_char_ids': torch.randint(0, 64, (4, 50)),
    'negative_trigram_ids': torch.randint(0, 20000, (4, 3, 3, 30)),  # 3 neg, 3 hashes
    'negative_char_ids': torch.randint(0, 64, (4, 3, 50)),
}
with torch.no_grad():
    outputs_mh = model(batch_mh)
print(f"  Multi-hash query emb: {outputs_mh['query_embeddings'].shape}")
print("  [PASS] SOTA Encoder works (single-hash and multi-hash)")

# 3. Test processor
print("\n[3] Testing Multi-Hash Processor...")
from data.processor import CharacterTrigramProcessor

proc = CharacterTrigramProcessor()
streams = proc.text_to_trigrams_multi("chicken biryani")
print(f"  Hash streams: {len(streams)}")
print(f"  Stream lengths: {[len(s) for s in streams]}")
print(f"  MD5 first 3:  {streams[0][:3]}")
print(f"  CRC32 first 3: {streams[1][:3]}")
print(f"  FNV1a first 3: {streams[2][:3]}")
assert streams[0][:3] != streams[1][:3], "Hash streams should differ!"
print("  [PASS] Multi-hash processor works")

# 4. Test augmentation
print("\n[4] Testing Enhanced Augmentation...")
from data.augment import DataAugmenter

aug = DataAugmenter()
sample = {'query': 'chicken biryani', 'target_entity': 'Biryani', 'category': 'main'}
augs = aug.augment_sample(sample, multiplier=5)
print(f"  Augmented: {len(augs)} samples")
types = [s.get('aug_type', '?') for s in augs]
print(f"  Types: {types}")
diffs = [s.get('difficulty', 0) for s in augs]
print(f"  Difficulties: {diffs}")

# Test phonetic confusion
phon = aug.generate_phonetic_confusion("chicken biryani")
print(f"  Phonetic: '{phon}'")
trans = aug.generate_transposition("chicken biryani")
print(f"  Transposition: '{trans}'")
print("  [PASS] Enhanced augmentation works")

# 5. Test config
print("\n[5] Testing Config...")
from training.config import TrainingConfig, DEFAULT_CONFIG

assert DEFAULT_CONFIG.temperature == 0.05, f"Temperature should be 0.05, got {DEFAULT_CONFIG.temperature}"
assert DEFAULT_CONFIG.batch_size == 128, f"Batch size should be 128, got {DEFAULT_CONFIG.batch_size}"
assert DEFAULT_CONFIG.num_epochs == 25, f"Epochs should be 25, got {DEFAULT_CONFIG.num_epochs}"
assert DEFAULT_CONFIG.num_negatives == 7, f"Negatives should be 7, got {DEFAULT_CONFIG.num_negatives}"
assert DEFAULT_CONFIG.loss_type == 'sota', f"Loss type should be 'sota', got {DEFAULT_CONFIG.loss_type}"
assert DEFAULT_CONFIG.use_self_teaching == True
assert DEFAULT_CONFIG.use_multi_positive == True
print(f"  Temperature: {DEFAULT_CONFIG.temperature}")
print(f"  Batch size: {DEFAULT_CONFIG.batch_size}")
print(f"  Epochs: {DEFAULT_CONFIG.num_epochs}")
print(f"  Negatives: {DEFAULT_CONFIG.num_negatives}")
print(f"  Loss type: {DEFAULT_CONFIG.loss_type}")
print("  [PASS] Config validated")

# Summary
print("\n" + "=" * 50)
print("ALL VERIFICATIONS PASSED!")
print("=" * 50)
param_size_mb = params * 4 / (1024 * 1024)  # float32
print(f"  Model: {params:,} params (~{param_size_mb:.1f} MB)")
print(f"  Loss: SOTALoss (InBatch + MultiPositive + SelfTeaching)")
print(f"  Processor: 3-hash (MD5, CRC32, FNV-1a)")
print(f"  Augmentation: 6 types with difficulty scoring")

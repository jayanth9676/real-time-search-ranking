# Swiggy Real-Time Search Ranking

This repository implements **SwiggyRanker**, a highly efficient and accurate real-time semantic search ranking model for food discovery apps like Swiggy. 

It explores multiple iterations (`v1/`, `v2/`, `v3/`) to refine search relevance for noisy, typo-prone, Hinglish short-text food queries. 

## Model Architecture: DualStreamBiEncoder (v3)

The flagship model in `v3` utilizes a dual-path architecture to capture both typo-tolerance and deep semantic meaning:
- **Stream A (Trigram Hash Encoders):** Extracts boundary-marked trigrams and hashes them using 3 independent hash functions (MD5, CRC32, FNV-1a) to compute an `EmbeddingBag`. This significantly reduces hash collision noise.
- **Stream B (Character-level CNNs):** A multi-scale temporal Convolutional Network (Kim-CNN style) across distinct receptive fields (kernel sizes 2, 3, 4, 5) enhanced with a Squeeze-and-Excitation (SE) channel recalibration block.
- **Gated Cross-Attention Fusion:** Adaptively merges both streams via a sigmoid gate and projects them into a 128-dimensional dense semantic embedding. L2 normalized for efficient cosine-similarity lookups.

This is fundamentally a **Bi-Encoder** architecture, training on `(query, positive, negative)` triplets via an InfoNCE contrastive loss function optimized for high latency requirements (<10ms per query execution). 

## Constraints Met 

1. **Size Constraints**: Model under 20MB (achieved lightweight ~4.2MB size with just ~1.04M parameters).
2. **Speed / Latency Constrains**: Employs an approximate nearest neighbor (ANN) capable index with extremely fast Dot/Cosine projections instead of heavyweight transformers.

## Structure

- `/v1` : Initial baseline and data scaffolding
- `/v2` : Extensive iteration, experimentation logs, synthetic expansions
- `/v3` : The finalized and optimized state-of-the-art `SwiggyRanker` implementation (`model.py`, `train.py`, `test_all.py`).

## Quickstart

Navigate to `v3` to test the finalized optimized model:
```bash
cd v3
python test_all.py
```

This runs a comprehensive smoke-test testing index building, model architecture logic, memory sizes, data augmenters, BM25 fallback systems, and latency boundaries.

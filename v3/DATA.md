# DATA.md — SwiggyRanker v1.0

## Overview

All training data was created from scratch using a combination of:
1. **LLM-generated seed queries** (per the assignment's data generation prompt)
2. **Rule-based programmatic augmentation** (7 strategies)  
3. **A curated entity catalog** of 150+ realistic Swiggy entities

No external datasets were scraped. No proprietary data was used. No API was abused.

---

## 1. Seed Query Generation

**Source:** `data.json` (108 queries × 8 categories)

**Generation prompt used** (as specified in the assignment):
```
Generate 100 realistic food delivery app search queries that Indian users would type.
Cover these categories equally: exact dish names, misspelled dish names, cuisine types,
dietary preferences (veg, keto, jain), occasion-based (party, quick lunch),
attribute-based (spicy, less oily), Hinglish queries, vague/exploratory queries.
Format as JSON: [{"query": "...", "category": "...", "expected_keywords": [...]}]
```

The output was reviewed and extended to 108 queries with ground-truth `target_entity` labels added.

**Category distribution:**

| Category | Count |
|---|---|
| Exact dish names | 12 |
| Misspelled dish names | 13 |
| Cuisine types | 12 |
| Dietary preferences | 12 |
| Occasion-based | 12 |
| Attribute-based | 12 |
| Hinglish queries | 13 |
| Vague/exploratory | 12 |

**Total:** 108 (query, entity) ground-truth seed pairs

---

## 2. Entity Catalog

**Source:** Handcrafted (`src/data.py → ENTITY_CATALOG`)

150+ entities designed to mirror a realistic Swiggy catalog in a metro city:

| Type | Count |
|---|---|
| `[REST]` Restaurants | 25 |
| `[DISH]` Main courses | 40+ |
| `[DISH]` Breakfast / snacks | 12 |
| `[DISH]` Street food / chaat | 6 |
| `[DISH]` Chinese / Indo-Chinese | 8 |
| `[DISH]` Tandoori / grilled | 8 |
| `[DISH]` Western / Continental | 15 |
| `[DISH]` Healthy / dietary | 9 |
| `[DISH]` Desserts / sweets | 8 |
| `[DISH]` Drinks / beverages | 3 |
| `[DISH]` Late-night | 2 |

**Total:** 136 unique entities in the base catalog (additional entities added from seeds if needed)

---

## 3. Data Augmentation

**Module:** `src/data.py → DataAugmenter`

7 augmentation strategies with distinct difficulty weights for curriculum learning:

| Strategy | Description | Difficulty | Example |
|---|---|---|---|
| `typo_keyboard` | Keyboard-adjacent character substitution | 0.3 | `chicken` → `chucken` |
| `typo_delete` | Delete a non-boundary character from a word | 0.3 | `biryani` → `biryni` |
| `typo_insert` | Insert a random character | 0.3 | `paneer` → `paneeer` |
| `hinglish` | Translate English words to Hindi transliterations | 0.5 | `spicy chicken` → `teekha murgi` |
| `phonetic` | Apply phonetic confusion rules (ph↔f, sh↔s) | 0.6 | `chicken` → `chiken` |
| `transposition` | Swap two adjacent characters | 0.3 | `masala` → `masala` → `msaala` |
| `space_variation` | Merge or split words | 0.2 | `fried rice` → `friedrice` |

**Augmentation multiplier:** 6 × per seed query  
**Total training samples:**  
`108 seeds × (1 original + 6 augmented) = 756 samples × train/val split`  
Each sample paired with 7 hard negatives from BM25-based selection.

**Per-sample metadata:**
- `augmented: bool` — whether this is an augmented variant
- `aug_type: str` — name of augmentation strategy applied
- `difficulty: float` — used for curriculum weighting in Stage 2

---

## 4. Preprocessing Steps

1. **Lowercasing** — all text lowercased before encoding
2. **Boundary marking** — `"chicken"` → `"#chicken#"` for trigram extraction
3. **Trigram extraction** — overlapping char-3-grams with 3 hash functions
4. **Character ID mapping** — chars mapped to ASCII codes 0–127 (covers English + Hinglish characters)
5. **Padding/truncation** — char sequences padded to 64 chars
6. **BK-tree normalization** — applied at inference time only (not during training) to avoid data leakage

---

## 5. Train/Validation Split

- **Validation ratio:** 10% (held out before augmentation to prevent contamination)
- **Random seed:** 42 (fully reproducible)
- **Validation metric:** Recall@5 on the clean seed pairs
- **Early stopping:** patience=5 epochs on validation Recall@5

---

## 6. Hard Negative Mining

For each positive (query, entity) pair, 7 negatives are selected by BM25 scoring:
- Top `n//2` entities with highest BM25 overlap to the positive entity (hard)
- Random `n//2` entities from the rest of the catalog (easy)

This mirrors the STAR training strategy (Zhan et al. 2021) for mixing hard and random negatives.

---

## 7. Data Quality Validation

Manual review of seed queries ensures:
- All 8 Swiggy-realistic categories are covered
- Hinglish queries are correctly transliterated (not machine-translated)
- Misspellings are realistic (keyboard-adjacent, not random)
- Target entities are unambiguous and in the catalog
- No duplicate queries

---

*Total data pipeline: 108 seeds → 756 training samples → 7 negatives each → ~5,292 effective triplets per epoch*

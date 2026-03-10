# Data Documentation

## Data Sources

### Primary Dataset: `data.json`

The primary dataset consists of 108 food delivery search queries covering 8 categories:

| Category | Count | Examples |
|----------|-------|----------|
| Exact dish names | 14 | "Paneer butter masala", "Masala dosa" |
| Misspelled dish names | 13 | "chiken biryani", "paner tika" |
| Cuisine types | 12 | "authentic south indian", "north indian thali" |
| Dietary preferences | 12 | "pure veg family restaurant", "jain pav bhaji" |
| Occasion-based | 12 | "quick lunch combos", "birthday cake 1kg" |
| Attribute-based | 12 | "extra spicy chicken wings", "less oily chole bhature" |
| Hinglish queries | 13 | "kuch meetha ho jaye", "bhook lagi hai kuch teekha" |
| Vague/exploratory | 13 | "what to eat right now", "best food in the city" |

### External Datasets (Available but not used)

The following Kaggle datasets are available for future expansion:

1. **ashishjangra27/swiggy-restaurants-dataset** (6,304 downloads)
   - All restaurants listed on Swiggy in India
   - ~148MB

2. **abhijitdahatonde/swiggy-restuarant-dataset** (14,235 downloads)
   - Swiggy restaurant data
   - ~257KB

3. **sulphatet/swiggy-food-menu-dataset-with-scraper** (437 downloads)
   - Restaurant menu items from Swiggy
   - Includes web scraper

## Data Augmentation

### Augmentation Strategies

We apply programmatic augmentation to expand the training set:

1. **Typo Injection** (3x multiplier)
   - Keyboard proximity swaps
   - Character deletions
   - Duplicate characters
   - Random character replacements

2. **Hinglish Conversion** (2x multiplier)
   - English to Hindi transliterations
   - Addition of "wala" suffix

3. **Space Variations** (2x multiplier)
   - Missing spaces between words
   - Extra space removal

### Augmentation Pipeline

```python
from data.augment import load_and_augment

# Load and augment data
augmented_data = load_and_augment('data.json', multiplier=3)
# Generates ~432 training samples from 108 seed queries
```

## Data Processing

### Character Trigram Hashing

The core of our typo tolerance is character trigram hashing:

1. **Boundary Marking**: Add `#` to start and end of each word
   - "pizza" → "#pizza#"

2. **Trigram Extraction**: Extract overlapping 3-character sequences
   - "#pizza#" → ["#pi", "piz", "izz", "zza", "za#"]

3. **Hashing**: Hash trigrams to fixed vocabulary size (20,000 buckets)
   - Uses MD5 hash modulo vocabulary size

### Why Trigrams?

- **Typo Robustness**: Misspelled words share trigrams with correct words
  - "chiken" → {"#ch", "chi", "hik", "ike", "ken", "en#"}
  - "chicken" → {"#ch", "chi", "hik", "ike", "cken", "ken", "en#"}
  - Intersection provides strong matching signal

- **Language Agnostic**: Works for Hindi, English, Hinglish
- **No OOV**: Any character sequence can be hashed
- **Memory Efficient**: Fixed vocabulary size

### Raw Character Encoding

For the Kim-CNN stream, we use raw character IDs:

- Vocabulary: a-z, 0-9, Hindi Devanagari range
- Max length: 50 characters
- Padding: 0 for shorter sequences

## Training Data Format

```json
{
  "query": "chiken biryni",
  "target_entity": "[DISH] Chicken Biryani",
  "category": "misspelled dish names",
  "augmented": false
}
```

## Preprocessing Steps

1. Load JSON data
2. Generate augmented variants
3. Extract unique entities for indexing
4. Create (query, positive, negative) triplets
5. Convert to tensor format with padding

## Data Quality Validation

- All queries mapped to valid target entities
- No duplicate (query, entity) pairs in test set
- Category balance maintained during augmentation
- Entity coverage verified for all query types

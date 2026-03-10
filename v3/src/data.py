"""
src/data.py - Data generation, augmentation and loading for SwiggyRanker v1.0

Pipeline:
  1. ENTITY_CATALOG    — 150+ realistic Swiggy entities ([REST] + [DISH])
  2. SEED_PAIRS        — (query, entity) ground-truth pairs (from data.json + extras)
  3. DataAugmenter     — 7 augmentation strategies with difficulty scoring
  4. DataGenerator     — builds training triplets (query, positive, negatives)
  5. SwiggyDataset     — PyTorch Dataset wrapping triplets
  6. create_dataloader — factory building train/val split DataLoaders

Augmentation strategies (difficulty weights):
  1. typo_keyboard     (d=0.3) — keyboard proximity character swap
  2. typo_delete       (d=0.3) — character deletion
  3. typo_insert       (d=0.3) — character insertion
  4. hinglish          (d=0.5) — English word → Hindi transliteration
  5. phonetic          (d=0.6) — phonetic confusion (ph↔f, sh↔s)
  6. transposition     (d=0.3) — adjacent character transposition
  7. space_variation   (d=0.2) — merge or split words
"""

import json
import random
import math
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader


# ──────────────────────────────────────────────────────────────────────────────
# Comprehensive entity catalog (150+ realistic Swiggy entities)
# ──────────────────────────────────────────────────────────────────────────────

ENTITY_CATALOG: List[str] = [
    # ── Restaurants ──
    "[REST] Biryani Blues",
    "[REST] Barbeque Nation",
    "[REST] McDonald's",
    "[REST] Domino's Pizza",
    "[REST] Subway",
    "[REST] KFC",
    "[REST] Pizza Hut",
    "[REST] Burger King",
    "[REST] Haldiram's",
    "[REST] Saravana Bhavan",
    "[REST] Mainland China",
    "[REST] Wow! Momo",
    "[REST] Faasos",
    "[REST] Box8",
    "[REST] Behrouz Biryani",
    "[REST] Rebels Food",
    "[REST] Punjabi Dhaba",
    "[REST] The New Delhi Dhaba",
    "[REST] Rameshwaram Cafe",
    "[REST] Pure Veg Family Dine",
    "[REST] Halal Non-Veg Restaurant",
    "[REST] Veg Indo-Chinese Corner",
    "[REST] Indo-Chinese Wok",
    "[REST] Premium Italian Cafe",
    "[REST] Chicken Specialties Kitchen",

    # ── Indian Main Course ──
    "[DISH] Paneer Butter Masala",
    "[DISH] Chicken Biryani",
    "[DISH] Mutton Biryani",
    "[DISH] Hyderabadi Chicken Dum Biryani",
    "[DISH] Royal Mutton Biryani",
    "[DISH] Veg Biryani",
    "[DISH] Butter Chicken",
    "[DISH] Dal Makhani",
    "[DISH] Palak Paneer",
    "[DISH] Chicken Tikka Masala",
    "[DISH] Mutton Rogan Josh",
    "[DISH] Mutton Korma",
    "[DISH] Mughlai Chicken Curry",
    "[DISH] Shahi Paneer",
    "[DISH] Rajma Chawal Bowl",
    "[DISH] Homestyle Dal Chawal",
    "[DISH] Dal Tadka",
    "[DISH] Dhaba Dal Tadka",
    "[DISH] Chole Bhature",
    "[DISH] Special Chole Bhature",
    "[DISH] Homestyle Chole Bhature",
    "[DISH] Jain Pav Bhaji",
    "[DISH] Puri Bhaji",

    # ── Indian Breakfast / Snacks ──
    "[DISH] Masala Dosa",
    "[DISH] Plain Dosa",
    "[DISH] Ragi Dosa",
    "[DISH] Medu Vada",
    "[DISH] South Indian Meals",
    "[DISH] Aloo Paratha",
    "[DISH] Poha & Upma Combo",
    "[DISH] Punjabi Samosa (2 pcs)",
    "[DISH] Onion Pakoda Combo",
    "[DISH] Vada Pav",
    "[DISH] Maharashtrian Snacks",
    "[DISH] Steamed Thatte Idli",

    # ── Bread / Rice ──
    "[DISH] Garlic Naan",
    "[DISH] Tandoori Roti",
    "[DISH] Rumali Roti",
    "[DISH] North Indian Deluxe Thali",
    "[DISH] Deluxe Jain Thali",
    "[DISH] Mini Veg Thali",
    "[DISH] Executive Lunch Combo",
    "[DISH] Family Biryani Pack",
    "[DISH] Party Combos",

    # ── Street Food / Chaat ──
    "[DISH] Pani Puri",
    "[DISH] Bhel Puri",
    "[DISH] Dahi Puri",
    "[DISH] Aloo Tikki Chaat",
    "[DISH] Ragda Pattice",
    "[DISH] Samosa Chaat",

    # ── Chinese / Indo-Chinese ──
    "[DISH] Veg Hakka Noodles",
    "[DISH] Veg Chowmein",
    "[DISH] Chicken Fried Rice",
    "[DISH] Veg Manchurian",
    "[DISH] Chicken Manchurian",
    "[DISH] Sweet & Sour Chicken",
    "[DISH] Spicy Korean Ramen",
    "[DISH] Desi Chinese Noodles",

    # ── Tandoori / Grilled ──
    "[DISH] Tandoori Chicken",
    "[DISH] Chicken Tikka",
    "[DISH] Paneer Tikka",
    "[DISH] Tandoori Malai Chaap",
    "[DISH] Seekh Kebab",
    "[DISH] Chicken Shawarma Roll",
    "[DISH] Grilled Chicken Breast",
    "[DISH] Lemon Herb Grilled Fish",

    # ── Western / Continental ──
    "[DISH] Margherita Pizza",
    "[DISH] Farmhouse Pizza",
    "[DISH] Mexican Veggie Pizza",
    "[DISH] Match Day Pizza Combo",
    "[DISH] Penne Alfredo Pasta",
    "[DISH] Alfredo White Sauce Pasta",
    "[DISH] Spaghetti Aglio Olio",
    "[DISH] Chef's Special Truffle Pasta",
    "[DISH] Jumbo Maharaja Burger",
    "[DISH] Plant-Based Vegan Burger",
    "[DISH] Stuffed Garlic Bread",
    "[DISH] Ghost Pepper Chicken Wings",
    "[DISH] Spicy Chicken Wings",
    "[DISH] Peri Peri French Fries",
    "[DISH] Cheesy Nachos & Popcorn",

    # ── Healthy / Dietary ──
    "[DISH] Keto Chicken Salad",
    "[DISH] Mediterranean Greek Salad",
    "[DISH] Quinoa Salad Bowl",
    "[DISH] Healthy Low Carb Salad",
    "[DISH] Fruit Salad with Honey",
    "[DISH] Sugar-Free Badam Halwa",
    "[DISH] Vegan Almond Milk Ice Cream",
    "[DISH] Sunday Brunch Platter",
    "[DISH] Bengali Rasgulla",

    # ── Desserts / Sweets ──
    "[DISH] Gulab Jamun",
    "[DISH] Chocolate Truffle Cake 1KG",
    "[DISH] Premium Red Velvet Cake",
    "[DISH] Vanilla Ice Cream Scoop",
    "[DISH] Mango Lassi",
    "[DISH] Sweet Lassi",
    "[DISH] Cold Coffee with Ice Cream",
    "[DISH] Ferrero Rocher Pastry",

    # ── Drinks / Beverages ──
    "[DISH] Masala Chai",
    "[DISH] Filter Coffee South Indian",
    "[DISH] Hot Sweet Corn Soup",

    # ── Late Night ──
    "[DISH] Late Night Fries & Burger",
    "[DISH] Midnight Masala Maggi",
]

# Pre-build entity lookup for faster entity normalization
ENTITY_SET = set(ENTITY_CATALOG)


# ──────────────────────────────────────────────────────────────────────────────
# Augmentation Engine
# ──────────────────────────────────────────────────────────────────────────────

KEYBOARD_NEIGHBORS: Dict[str, List[str]] = {
    "a": ["q","w","s","z"], "b": ["v","g","h","n"], "c": ["x","d","f","v"],
    "d": ["s","e","r","f","c","x"], "e": ["w","s","d","r"], "f": ["d","r","t","g","v"],
    "g": ["f","t","y","h","b"], "h": ["g","y","u","j","n","b"], "i": ["u","j","k","o"],
    "j": ["h","u","i","k","m","n"], "k": ["j","i","o","l","m"], "l": ["k","o","p"],
    "m": ["n","j","k"], "n": ["b","h","j","m"], "o": ["i","k","l","p"],
    "p": ["o","l"], "q": ["w","a"], "r": ["e","d","f","t"], "s": ["a","w","e","d","x","z"],
    "t": ["r","f","g","y"], "u": ["y","h","j","i"], "v": ["c","f","g","b"],
    "w": ["q","a","s","e"], "x": ["z","s","d","c"], "y": ["t","g","h","u"],
    "z": ["a","s","x"],
}

PHONETIC_PAIRS: List[Tuple[str, str]] = [
    ("ph","f"), ("sh","s"), ("th","t"), ("ck","k"), ("ch","c"),
    ("ee","i"), ("oo","u"), ("aa","a"), ("kh","k"), ("gh","g"),
    ("dh","d"), ("bh","b"), ("ai","e"), ("au","o"), ("tion","shun"),
    ("ey","i"), ("qu","kw"), ("wh","w"), ("ght","t"), ("mb","m"),
]

HINGLISH_MAP: Dict[str, str] = {
    "chicken": "chikan", "mutton": "gosht", "paneer": "paneer",
    "egg": "anda", "fish": "machli", "biryani": "birani",
    "rice": "chawal", "bread": "roti", "naan": "naan",
    "paratha": "paratha", "curry": "salan", "masala": "masala",
    "spicy": "teekha", "sweet": "mitha", "hot": "garam",
    "cold": "thanda", "onion": "pyaaz", "tomato": "tamatar",
    "potato": "aloo", "dal": "dal", "chole": "chole",
    "salad": "salad", "cream": "malai", "soup": "shorba",
    "snacks": "nashta", "sweets": "mithai", "water": "pani",
    "food": "khana", "hungry": "bhook", "lunch": "dopahar",
    "dinner": "raat", "breakfast": "nashta", "restaurant": "hotel",
    "tea": "chai", "coffee": "coffee", "butter": "butter",
    "garlic": "lehsun", "veg": "sabzi", "fresh": "taza",
    "fast": "jaldi", "good": "accha", "quick": "jaldi",
    "healthy": "sehatmand", "crispy": "kurkura",
}

SYNONYMS: Dict[str, List[str]] = {
    "spicy": ["hot", "fiery", "piquant", "teekha"],
    "chicken": ["murgi", "poultry", "chikan"],
    "veg": ["vegetarian", "veggie", "plant-based", "sabzi"],
    "biryani": ["birani", "briyan", "rice dish"],
    "pizza": ["piza", "pizzo"],
    "burger": ["burgr", "sandwich"],
    "healthy": ["low-fat", "light", "nutritious", "diet"],
    "quick": ["fast", "instant", "speedy"],
    "restaurant": ["place", "eatery", "diner", "dhaba"],
    "sweet": ["meetha", "sugary", "dessert"],
    "lunch": ["midday meal", "afternoon food", "dopahar ka khana"],
    "dinner": ["evening meal", "raat ka khana"],
}


class DataAugmenter:
    """
    Produces 7 types of query augmentations with difficulty labels
    for curriculum learning.
    """

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    # ── Strategy 1: Keyboard-adjacent typo ──
    def typo_keyboard(self, text: str) -> str:
        words = text.split()
        if not words:
            return text
        idx = self.rng.randint(0, len(words) - 1)
        word = list(words[idx])
        for ci, ch in enumerate(word):
            if ch in KEYBOARD_NEIGHBORS and self.rng.random() < 0.5:
                word[ci] = self.rng.choice(KEYBOARD_NEIGHBORS[ch])
                break
        words[idx] = "".join(word)
        return " ".join(words)

    # ── Strategy 2: Character deletion ──
    def typo_delete(self, text: str) -> str:
        words = text.split()
        if not words:
            return text
        idx = self.rng.randint(0, len(words) - 1)
        word = list(words[idx])
        if len(word) > 2:
            del_idx = self.rng.randint(1, len(word) - 2)
            word.pop(del_idx)
        words[idx] = "".join(word)
        return " ".join(words)

    # ── Strategy 3: Character insertion ──
    def typo_insert(self, text: str) -> str:
        words = text.split()
        if not words:
            return text
        idx = self.rng.randint(0, len(words) - 1)
        word = list(words[idx])
        ins_pos = self.rng.randint(0, len(word))
        ins_char = self.rng.choice("abcdefghijklmnopqrstuvwxyz")
        word.insert(ins_pos, ins_char)
        words[idx] = "".join(word)
        return " ".join(words)

    # ── Strategy 4: Hinglish transliteration ──
    def hinglish(self, text: str) -> str:
        words = text.split()
        for i, word in enumerate(words):
            wl = word.lower()
            if wl in HINGLISH_MAP and self.rng.random() > 0.4:
                words[i] = HINGLISH_MAP[wl]
        # Optionally add Hindi suffixes
        if self.rng.random() < 0.3:
            suffix = self.rng.choice([" wala", " wali", " chahiye", " do"])
            words.append(suffix.strip())
        return " ".join(words)

    # ── Strategy 5: Phonetic confusion ──
    def phonetic(self, text: str) -> str:
        result = text.lower()
        pairs = self.rng.sample(PHONETIC_PAIRS, min(3, len(PHONETIC_PAIRS)))
        for orig, repl in pairs:
            if orig in result and self.rng.random() > 0.4:
                result = result.replace(orig, repl, 1)
        return result

    # ── Strategy 6: Character transposition ──
    def transposition(self, text: str) -> str:
        chars = list(text)
        if len(chars) < 4:
            return text
        idx = self.rng.randint(1, len(chars) - 2)
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        return "".join(chars)

    # ── Strategy 7: Space variation ──
    def space_variation(self, text: str) -> str:
        words = text.split()
        if len(words) >= 2 and self.rng.random() > 0.5:
            # Merge two adjacent words
            i = self.rng.randint(0, len(words) - 2)
            words[i] = words[i] + words[i + 1]
            del words[i + 1]
        elif self.rng.random() > 0.7 and len(words) > 0:
            # Split one word in the middle
            i = self.rng.randint(0, len(words) - 1)
            w = words[i]
            if len(w) > 3:
                mid = self.rng.randint(2, len(w) - 1)
                words[i] = w[:mid]
                words.insert(i + 1, w[mid:])
        return " ".join(words)

    def augment(self, query: str, multiplier: int = 6) -> List[Dict[str, Any]]:
        """
        Generate `multiplier` augmented variants of a query.
        Returns list of dicts with keys: query, augmented (bool), aug_type, difficulty.
        """
        strategies = [
            ("typo_keyboard",  self.typo_keyboard,  0.3),
            ("typo_delete",    self.typo_delete,     0.3),
            ("typo_insert",    self.typo_insert,     0.3),
            ("hinglish",       self.hinglish,        0.5),
            ("phonetic",       self.phonetic,        0.6),
            ("transposition",  self.transposition,   0.3),
            ("space_variation",self.space_variation, 0.2),
        ]
        results = []
        for _ in range(multiplier):
            name, fn, diff = self.rng.choice(strategies)
            new_q = fn(query)
            results.append({
                "query":      new_q,
                "augmented":  True,
                "aug_type":   name,
                "difficulty": diff,
            })
        return results


# ──────────────────────────────────────────────────────────────────────────────
# Data Generator
# ──────────────────────────────────────────────────────────────────────────────

class DataGenerator:
    """
    Builds the full training dataset from seed pairs.

    For each (query, entity) seed:
    1. Generate `aug_multiplier` augmented queries → (aug_query, entity)
    2. Store original pair as (augmented=False)
    3. Build entity → sample index for multi-positive tracking

    Also provides:
    - get_bm25_hard_negatives: returns entity strings that are lexically
      similar to a query but are NOT the correct target (hard negatives)
    """

    def __init__(
        self,
        seed_path: str,
        entity_catalog: Optional[List[str]] = None,
        aug_multiplier: int = 6,
        rng_seed: int = 42,
    ):
        self.aug_multiplier  = aug_multiplier
        self.entity_catalog  = entity_catalog or ENTITY_CATALOG
        self.augmenter       = DataAugmenter(seed=rng_seed)
        self.rng             = random.Random(rng_seed)

        # Load seed pairs
        with open(seed_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        # Canonicalize entities — if entity from seed not in catalog, add it
        self.seeds: List[Dict[str, str]] = []
        for item in raw:
            entity = item.get("target_entity", "").strip()
            if entity and entity not in ENTITY_SET:
                self.entity_catalog.append(entity)
                ENTITY_SET.add(entity)
            if entity:
                self.seeds.append({"query": item["query"], "entity": entity,
                                   "category": item.get("category", "")})

        print(f"  Seeds loaded: {len(self.seeds)} pairs, catalog: {len(self.entity_catalog)} entities")

    def build_training_samples(self) -> List[Dict[str, Any]]:
        """Expand seeds with augmentation; returns flat list of training samples."""
        samples = []
        for seed in self.seeds:
            # Original (clean) sample
            samples.append({
                "query":      seed["query"],
                "entity":     seed["entity"],
                "category":   seed["category"],
                "augmented":  False,
                "aug_type":   "original",
                "difficulty": 0.0,
            })
            # Augmented variants
            for aug in self.augmenter.augment(seed["query"], self.aug_multiplier):
                samples.append({
                    "query":     aug["query"],
                    "entity":    seed["entity"],
                    "category":  seed["category"],
                    "augmented": aug["augmented"],
                    "aug_type":  aug["aug_type"],
                    "difficulty":aug["difficulty"],
                })
        return samples

    def build_entity_index(
        self, samples: List[Dict[str, Any]]
    ) -> Dict[str, List[int]]:
        """Map entity → list of sample indices (for multi-positive mask building)."""
        idx: Dict[str, List[int]] = defaultdict(list)
        for i, s in enumerate(samples):
            idx[s["entity"]].append(i)
        return dict(idx)

    def get_negative_entities(self, pos_entity: str, n: int = 7) -> List[str]:
        """
        BM25-style hard negative selection: pick entities from catalog that
        share ngrams with pos_entity but are different.
        Falls back to random negatives if BM25 finds none.
        """
        pos_words = set(pos_entity.lower().split())
        scored = []
        for e in self.entity_catalog:
            if e == pos_entity:
                continue
            e_words = set(e.lower().split())
            overlap = len(pos_words & e_words)
            scored.append((overlap, e))
        scored.sort(key=lambda x: -x[0])

        # Take top n/2 hard negatives + n/2 random
        n_hard  = n // 2
        n_rand  = n - n_hard
        hard    = [e for _, e in scored[:n_hard] if _ > 0]
        non_pos = [e for e in self.entity_catalog if e != pos_entity and e not in set(hard)]
        rand    = self.rng.sample(non_pos, min(n_rand, len(non_pos)))
        negatives = (hard + rand)[:n]
        # Pad if not enough
        while len(negatives) < n:
            negatives.append(self.rng.choice(
                [e for e in self.entity_catalog if e != pos_entity]
            ))
        return negatives[:n]


# ──────────────────────────────────────────────────────────────────────────────
# PyTorch Dataset
# ──────────────────────────────────────────────────────────────────────────────

class SwiggyDataset(Dataset):
    """
    Each item returns a training triplet:
    {
        'query_text':      str,
        'positive_text':   str   (the target entity string),
        'negative_texts':  List[str]  (n hard negatives),
        'entity':          str,
        'is_augmented':    bool,
        'aug_type':        str,
        'difficulty':      float,
    }
    """

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        generator: DataGenerator,
        num_negatives: int = 7,
    ):
        self.samples       = samples
        self.generator     = generator
        self.num_negatives = num_negatives

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        negatives = self.generator.get_negative_entities(
            s["entity"], self.num_negatives
        )
        return {
            "query_text":    s["query"],
            "positive_text": s["entity"],
            "negative_texts": negatives,
            "entity":        s["entity"],
            "is_augmented":  s["augmented"],
            "aug_type":      s["aug_type"],
            "difficulty":    s["difficulty"],
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate: keep text lists as lists (model tokenizes internally)."""
    return {
        "query_texts":     [x["query_text"]     for x in batch],
        "positive_texts":  [x["positive_text"]  for x in batch],
        "negative_texts":  [x["negative_texts"] for x in batch],
        "entities":        [x["entity"]         for x in batch],
        "is_augmented":    [x["is_augmented"]   for x in batch],
        "aug_types":       [x["aug_type"]        for x in batch],
        "difficulties":    [x["difficulty"]      for x in batch],
    }


def create_dataloaders(
    seed_path: str,
    batch_size: int = 64,
    aug_multiplier: int = 6,
    val_ratio: float = 0.1,
    num_negatives: int = 7,
    rng_seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataGenerator]:
    """
    Factory function.

    Returns: (train_loader, val_loader, generator)
    """
    random.seed(rng_seed)
    gen     = DataGenerator(seed_path, aug_multiplier=aug_multiplier, rng_seed=rng_seed)
    samples = gen.build_training_samples()
    print(f"  Total samples after augmentation: {len(samples)}")

    # Shuffle and split
    random.shuffle(samples)
    val_n      = max(1, int(len(samples) * val_ratio))
    val_samp   = samples[:val_n]
    train_samp = samples[val_n:]

    train_ds = SwiggyDataset(train_samp, gen, num_negatives)
    val_ds   = SwiggyDataset(val_samp,   gen, num_negatives)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, drop_last=False,
    )
    return train_loader, val_loader, gen

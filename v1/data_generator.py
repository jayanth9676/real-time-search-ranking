import pandas as pd
import json
import random
import os
from typing import List, Dict, Any

def load_kaggle_data(csv_path: str = 'kaggle_data/swiggy_all_menus_india.csv') -> pd.DataFrame:
    """Load and process Kaggle Swiggy data."""
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} menu items")
    return df

def extract_unique_dishes(df: pd.DataFrame, min_rating: float = 0, min_count: int = 0) -> List[str]:
    """Extract unique dish names with filtering."""
    dish_stats = df.groupby('Dish Name').agg({
        'Rating': 'mean',
        'Rating Count': 'sum'
    }).reset_index()
    
    filtered = dish_stats[
        (dish_stats['Rating'] >= min_rating) & 
        (dish_stats['Rating Count'] >= min_count)
    ]
    
    return filtered['Dish Name'].unique().tolist()

def extract_dish_categories(df: pd.DataFrame) -> List[str]:
    """Extract unique categories."""
    return df['Category'].unique().tolist()

def generate_training_queries(dishes: List[str], categories: List[str]) -> List[Dict[str, Any]]:
    """Generate diverse training queries from dish names."""
    
    # Common query patterns
    query_patterns = [
        # Exact dish names
        lambda d: {"query": d.lower(), "target_entity": f"[DISH] {d}", "category": "exact"},
        lambda d: {"query": d.lower(), "target_entity": f"[DISH] {d}", "category": "exact"},
        
        # Without special chars
        lambda d: {"query": d.replace('-', ' ').lower(), "target_entity": f"[DISH] {d}", "category": "clean"},
        
        # Partial matches
        lambda d: {"query": ' '.join(d.split()[:2]).lower() if len(d.split()) > 2 else d.lower(), 
                   "target_entity": f"[DISH] {d}", "category": "partial"},
        
        # Category-based queries
        lambda d: {"query": f"{d.lower()} order", "target_entity": f"[DISH] {d}", "category": "order"},
        lambda d: {"query": f"want {d.lower()}", "target_entity": f"[DISH] {d}", "category": "want"},
        lambda d: {"query": f"{d.lower()} near me", "target_entity": f"[DISH] {d}", "category": "nearby"},
    ]
    
    training_data = []
    
    # Add category-based queries
    category_queries = [
        ("biryani", "Biryani"),
        ("pizza", "Pizza"),
        ("burger", "Burger"),
        ("pasta", "Pasta"),
        ("salad", "Salad"),
        ("soup", "Soup"),
        ("ice cream", "Ice Cream"),
        ("dosa", "Dosa"),
        ("idli", "Idli"),
        ("paratha", "Paratha"),
        ("thali", "Thali"),
        ("chaat", "Chaat"),
        ("samosa", "Samosa"),
        ("pakoda", "Pakoda"),
        ("coffee", "Coffee"),
        ("tea", "Tea"),
        ("lassi", "Lassi"),
        ("juice", "Juice"),
    ]
    
    for q, cat in category_queries:
        training_data.append({
            "query": q,
            "target_entity": f"[CATEGORY] {cat}",
            "category": "category"
        })
    
    # Generate queries from dishes
    for dish in dishes:
        try:
            patterns = random.sample(query_patterns, min(3, len(query_patterns)))
            for pattern in patterns:
                try:
                    item = pattern(dish)
                    if item['query'] and len(item['query']) > 2:
                        training_data.append(item)
                except:
                    pass
        except:
            pass
    
    return training_data

def generate_typo_queries(training_data: List[Dict]) -> List[Dict]:
    """Generate typo variants of queries."""
    
    keyboard_neighbors = {
        'a': ['q', 'w', 's', 'z'],
        'b': ['v', 'g', 'h', 'n'],
        'c': ['x', 'd', 'f', 'v'],
        'd': ['s', 'e', 'r', 'f', 'c', 'x'],
        'e': ['w', 's', 'd', 'r'],
        'f': ['d', 'r', 't', 'g', 'v', 'c'],
        'g': ['f', 't', 'y', 'h', 'b', 'v'],
        'h': ['g', 'y', 'u', 'j', 'n', 'b'],
        'i': ['u', 'j', 'k', 'o'],
        'j': ['h', 'u', 'i', 'k', 'm', 'n'],
        'k': ['j', 'i', 'o', 'l', 'm'],
        'l': ['k', 'o', 'p'],
        'm': ['n', 'j', 'k', 'l'],
        'n': ['b', 'h', 'j', 'm'],
        'o': ['i', 'k', 'l', 'p'],
        'p': ['o', 'l'],
        'q': ['w', 'a'],
        'r': ['e', 'd', 'f', 't'],
        's': ['a', 'w', 'e', 'd', 'x', 'z'],
        't': ['r', 'f', 'g', 'y'],
        'u': ['y', 'h', 'j', 'i'],
        'v': ['c', 'f', 'g', 'b'],
        'w': ['q', 'a', 's', 'e'],
        'x': ['z', 's', 'd', 'c'],
        'y': ['t', 'g', 'h', 'u'],
        'z': ['a', 's', 'x'],
    }
    
    typo_queries = []
    
    for item in training_data[:500]:  # Limit to avoid too many
        query = item['query']
        words = query.split()
        
        # Random typo injection
        if random.random() < 0.3 and len(words) > 0:
            idx = random.randint(0, len(words) - 1)
            word = list(words[idx])
            
            if len(word) > 2:
                typo_type = random.choice(['swap', 'delete', 'neighbor', 'duplicate'])
                
                if typo_type == 'swap' and len(word) > 1:
                    swap_idx = random.randint(0, len(word) - 2)
                    word[swap_idx], word[swap_idx + 1] = word[swap_idx + 1], word[swap_idx]
                elif typo_type == 'delete':
                    del_idx = random.randint(1, len(word) - 1)
                    word.pop(del_idx)
                elif typo_type == 'neighbor' and word[0] in keyboard_neighbors:
                    word[0] = random.choice(keyboard_neighbors[word[0]])
                elif typo_type == 'duplicate':
                    dup_idx = random.randint(0, len(word) - 1)
                    word.insert(dup_idx, word[dup_idx])
                
                words[idx] = ''.join(word)
                typo_query = ' '.join(words)
                
                typo_queries.append({
                    "query": typo_query,
                    "target_entity": item['target_entity'],
                    "category": f"typo_{typo_type}"
                })
    
    return typo_queries

def generate_hinglish_queries(training_data: List[Dict]) -> List[Dict]:
    """Generate Hinglish variants of queries."""
    
    hinglish_map = {
        'chicken': 'chikan',
        'mutton': 'gosht',
        'paneer': 'paneer',
        'biryani': 'birani',
        'rice': 'chawal',
        'bread': 'roti',
        'naan': 'naan',
        'curry': 'salan',
        'spicy': 'teekha',
        'sweet': 'mitha',
        'salad': 'salad',
        'fried': 'fried',
        'butter': 'butter',
        'cream': 'malai',
        'onion': 'pyaaz',
        'tomato': 'tamatar',
        'potato': 'aloo',
        'vegetable': 'sabzi',
        'lentils': 'dal',
        'soup': 'shorba',
        'snacks': 'nashta',
        'sweets': 'mithai',
        'drink': 'peene',
        'water': 'pani',
        'food': 'khana',
        'want': 'chahiye',
        'something': 'kuch',
        'lunch': 'dopahar',
        'dinner': 'raat',
        'breakfast': 'nashta',
        'thali': 'thali',
        'combo': 'combo',
    }
    
    hinglish_queries = []
    
    for item in training_data[:500]:
        query = item['query']
        words = query.split()
        
        if random.random() < 0.3:
            for i, word in enumerate(words):
                word_lower = word.lower()
                if word_lower in hinglish_map:
                    words[i] = hinglish_map[word_lower]
            
            hq = ' '.join(words)
            if hq != query:
                hinglish_queries.append({
                    "query": hq,
                    "target_entity": item['target_entity'],
                    "category": "hinglish"
                })
    
    return hinglish_queries

def generate_all_queries(csv_path: str = 'kaggle_data/swiggy_all_menus_india.csv', 
                        output_path: str = 'data.json'):
    """Generate complete training dataset."""
    
    print("Loading Kaggle data...")
    df = load_kaggle_data(csv_path)
    
    # Get unique dishes (top rated)
    print("Extracting unique dishes...")
    dishes = extract_unique_dishes(df, min_rating=3.0, min_count=5)
    print(f"Found {len(dishes)} unique dishes")
    
    # Get categories
    categories = extract_dish_categories(df)
    print(f"Found {len(categories)} categories")
    
    # Generate training queries
    print("Generating training queries...")
    training_data = generate_training_queries(dishes, categories)
    print(f"Generated {len(training_data)} base queries")
    
    # Generate typo variants
    print("Generating typo variants...")
    typo_data = generate_typo_queries(training_data)
    print(f"Generated {len(typo_data)} typo queries")
    
    # Generate hinglish variants
    print("Generating Hinglish variants...")
    hinglish_data = generate_hinglish_queries(training_data)
    print(f"Generated {len(hinglish_data)} Hinglish queries")
    
    # Combine all
    all_data = training_data + typo_data + hinglish_data
    
    # Deduplicate
    seen = set()
    unique_data = []
    for item in all_data:
        key = (item['query'].lower(), item['target_entity'])
        if key not in seen:
            seen.add(key)
            unique_data.append(item)
    
    print(f"Total unique training samples: {len(unique_data)}")
    
    # Save
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(unique_data, f, ensure_ascii=False, indent=2)
    
    print(f"Saved to {output_path}")
    return unique_data

if __name__ == "__main__":
    generate_all_queries()

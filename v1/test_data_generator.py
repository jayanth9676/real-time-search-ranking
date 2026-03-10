import pandas as pd
import json
import random
import os

def generate_test_data(csv_path: str = 'kaggle_data/swiggy_all_menus_india.csv', 
                      output_path: str = 'test_data.json'):
    """Generate test data from Kaggle data (different from training)."""
    
    # Load training data to avoid overlap
    with open('data.json', 'r') as f:
        train_data = json.load(f)
    
    train_queries = set(item['query'].lower() for item in train_data)
    train_targets = set(item['target_entity'].lower() for item in train_data)
    
    print(f"Training queries: {len(train_queries)}, targets: {len(train_targets)}")
    
    # Load Kaggle data
    df = pd.read_csv(csv_path)
    
    # Get unique dishes
    dish_stats = df.groupby('Dish Name').agg({
        'Rating': 'mean',
        'Rating Count': 'sum'
    }).reset_index()
    
    # Filter for high-rated dishes
    top_dishes = dish_stats[dish_stats['Rating'] >= 4.0]['Dish Name'].unique()[:500]
    
    test_queries = []
    
    # Generate diverse test queries
    test_patterns = [
        # Typos
        ("chiken biryni", "chicken biryani"),
        ("paneer butter masala", "paneer butter masala"),
        ("pizza", "pizza"),
        ("biryani", "biryani"),
        ("dosa", "dosa"),
        ("idli", "idli"),
        ("paratha", "paratha"),
        ("burger", "burger"),
        ("pasta", "pasta"),
        ("salad", "salad"),
        ("soup", "soup"),
        ("noodles", "noodles"),
        ("rice", "rice"),
        ("chinese", "chinese"),
        ("italian", "italian"),
        ("north indian", "north indian"),
        ("south indian", "south indian"),
        
        # Hinglish
        ("chikan birani", "chicken biryani"),
        ("naan roti", "naan roti"),
        ("pyaaz pakoda", "onion pakoda"),
        ("mithai", "sweets"),
        
        # Partial
        ("butter chicken", "butter chicken"),
        ("chicken tikka", "chicken tikka"),
        ("paneer gravy", "paneer gravy"),
        ("dal makhani", "dal makhani"),
        
        # Combined
        ("want chicken biryani", "biryani"),
        ("order pizza", "pizza"),
        ("healthy food", "salad"),
        ("jain thali", "jain thali"),
        
        # Regional
        ("dhum biryani", "biryani"),
        ("tandoor chicken", "tandoori chicken"),
        ("chaat papdi", "chaat"),
        
        # Misspellings
        ("mutton korma", "mutton korma"),
        ("fish fry", "fish fry"),
        ("prawns curry", "prawns"),
        
        # Code mixed
        ("bhook lagi hai", "hungry"),
        ("kuch spicy", "spicy"),
        ("less oily", "light"),
        
        # Vague
        ("something sweet", "dessert"),
        ("quick lunch", "lunch"),
        ("party food", "party"),
        ("late night", "night"),
        
        # Full dish names
        ("hyderabadi chicken dum biryani", "hyderabadi chicken dum biryani"),
        ("paneer butter masala", "paneer butter masala"),
        ("butter chicken", "butter chicken"),
        ("dal makhani", "dal makhani"),
        ("palak paneer", "palak paneer"),
        ("shahi paneer", "shahi paneer"),
        ("paneer tikka", "paneer tikka"),
        ("chicken tikka masala", "chicken tikka masala"),
        ("tandoori chicken", "tandoori chicken"),
        ("mutton rogan josh", "mutton rogan josh"),
    ]
    
    # Get all dish names for matching
    all_dishes = df['Dish Name'].unique().tolist()
    dish_lookup = {d.lower(): d for d in all_dishes}
    
    for query, expected_keyword in test_patterns:
        # Find matching target
        target = None
        
        # Try exact match first
        for dish in all_dishes:
            if expected_keyword.lower() in dish.lower():
                target = f"[DISH] {dish}"
                break
        
        if target is None:
            # Use keyword as category
            target = f"[CATEGORY] {expected_keyword.title()}"
        
        if target:
            test_queries.append({
                "query": query,
                "target_entity": target,
                "expected_keyword": expected_keyword
            })
    
    # Add more generated test queries from dishes
    for dish in random.sample(list(top_dishes), min(30, len(top_dishes))):
        if dish.lower() not in train_targets:
            test_queries.append({
                "query": dish.lower(),
                "target_entity": f"[DISH] {dish}",
                "expected_keyword": dish.lower()
            })
    
    print(f"Generated {len(test_queries)} test queries")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(test_queries, f, ensure_ascii=False, indent=2)
    
    print(f"Saved to {output_path}")
    return test_queries

if __name__ == "__main__":
    generate_test_data()

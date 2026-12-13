"""
Builds a reproducible 50-recipe NLP benchmark from real public recipes (TheMealDB)
alongside a semantic similarity evaluation set for ingredient canonicalization.
"""

import json
import os
import urllib.request
from typing import Dict, List

from src.recipe_parser import detect_allergens


TARGET_CATEGORIES = [
    ("Pasta", 5),
    ("Vegetarian", 6),
    ("Chicken", 6),
    ("Beef", 6),
    ("Seafood", 5),
    ("Pork", 4),
    ("Vegan", 4),
    ("Side", 5),
    ("Breakfast", 4),
    ("Dessert", 5),
]

SEMANTIC_EVAL_PAIRS = [
    # Valid grocery equivalents / synonyms / packaging variations (should match)
    {"recipe_term": "tomatoes", "store_term": "roma tomatoes", "is_match": True},
    {"recipe_term": "crushed tomatoes", "store_term": "canned crushed tomatoes", "is_match": True},
    {"recipe_term": "green onion", "store_term": "scallions", "is_match": True},
    {"recipe_term": "yellow onion", "store_term": "onion", "is_match": True},
    {"recipe_term": "red onion", "store_term": "purple onion", "is_match": True},
    {"recipe_term": "garlic", "store_term": "fresh garlic cloves", "is_match": True},
    {"recipe_term": "mozzarella cheese", "store_term": "shredded mozzarella", "is_match": True},
    {"recipe_term": "spaghetti", "store_term": "spaghetti pasta box", "is_match": True},
    {"recipe_term": "fresh basil", "store_term": "basil leaves", "is_match": True},
    {"recipe_term": "chickpeas", "store_term": "garbanzo beans", "is_match": True},
    {"recipe_term": "heavy cream", "store_term": "heavy whipping cream", "is_match": True},
    {"recipe_term": "cilantro", "store_term": "fresh coriander leaves", "is_match": True},
    {"recipe_term": "ground beef", "store_term": "minced beef", "is_match": True},
    {"recipe_term": "bell pepper", "store_term": "red bell pepper", "is_match": True},
    {"recipe_term": "olive oil", "store_term": "extra virgin olive oil", "is_match": True},
    {"recipe_term": "all-purpose flour", "store_term": "white wheat flour", "is_match": True},
    # Invalid substitutions / false visual collisions (should NOT match)
    {"recipe_term": "tomatoes", "store_term": "red onion", "is_match": False},
    {"recipe_term": "garlic", "store_term": "spaghetti noodles", "is_match": False},
    {"recipe_term": "olive oil", "store_term": "fresh basil", "is_match": False},
    {"recipe_term": "milk", "store_term": "almond milk", "is_match": False},
    {"recipe_term": "butter", "store_term": "peanut butter", "is_match": False},
    {"recipe_term": "chicken breast", "store_term": "ground beef", "is_match": False},
    {"recipe_term": "carrot", "store_term": "potato", "is_match": False},
    {"recipe_term": "mozzarella cheese", "store_term": "canned crushed tomatoes", "is_match": False},
    {"recipe_term": "sugar", "store_term": "salt", "is_match": False},
    {"recipe_term": "rice", "store_term": "spaghetti", "is_match": False},
    {"recipe_term": "lemon", "store_term": "orange juice", "is_match": False},
    {"recipe_term": "eggs", "store_term": "eggplant", "is_match": False},
    {"recipe_term": "milk", "store_term": "coconut cream", "is_match": False},
    {"recipe_term": "shrimp", "store_term": "tofu", "is_match": False},
]


def fetch_meals() -> Dict[str, dict]:
    meals: Dict[str, dict] = {}
    for letter in ["b", "c", "m", "p", "s", "t", "v"]:
        url = f"https://www.themealdb.com/api/json/v1/1/search.php?f={letter}"
        with urllib.request.urlopen(url, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for meal in payload.get("meals") or []:
            meals[meal["idMeal"]] = meal
    return meals


def extract_ground_truth_lines(meal: dict) -> List[dict]:
    items = []
    seen = set()
    for i in range(1, 21):
        ing = (meal.get(f"strIngredient{i}") or "").strip()
        meas = (meal.get(f"strMeasure{i}") or "").strip()
        if not ing:
            continue
        expected_name = " ".join(ing.lower().split())
        if expected_name in seen:
            continue
        seen.add(expected_name)
        raw_line = f"{meas} {ing}".strip() if meas else ing
        items.append({
            "raw_line": raw_line,
            "expected_name": expected_name,
            "expected_measure": meas,
            "expected_allergens": detect_allergens(expected_name),
        })
    return items


def build_benchmark(output_dir: str = "benchmarks"):
    meals = fetch_meals()
    by_cat: Dict[str, List[dict]] = {}
    for meal in sorted(meals.values(), key=lambda m: int(m["idMeal"])):
        cat = meal.get("strCategory", "Miscellaneous")
        lines = extract_ground_truth_lines(meal)
        if len(lines) >= 5:
            by_cat.setdefault(cat, []).append((meal, lines))

    selected = []
    used_ids = set()
    for cat, quota in TARGET_CATEGORIES:
        for meal, lines in by_cat.get(cat, [])[:quota]:
            selected.append((meal, lines))
            used_ids.add(meal["idMeal"])

    # Fill up to exactly 50 if any category had fewer than quota
    if len(selected) < 50:
        for cat in sorted(by_cat.keys()):
            for meal, lines in by_cat[cat]:
                if len(selected) >= 50:
                    break
                if meal["idMeal"] not in used_ids:
                    selected.append((meal, lines))
                    used_ids.add(meal["idMeal"])

    selected = selected[:50]

    recipes_txt_dir = os.path.join(output_dir, "recipes_50")
    os.makedirs(recipes_txt_dir, exist_ok=True)

    dataset = []
    for idx, (meal, lines) in enumerate(selected, 1):
        slug = "".join(c if c.isalnum() else "_" for c in meal["strMeal"].lower()).strip("_")
        txt_path = os.path.join(recipes_txt_dir, f"{idx:02d}_{slug[:35]}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"# {meal['strMeal']} ({meal.get('strCategory', '')})\n")
            for item in lines:
                f.write(item["raw_line"] + "\n")

        dataset.append({
            "index": idx,
            "id": meal["idMeal"],
            "title": meal["strMeal"],
            "category": meal.get("strCategory", ""),
            "area": meal.get("strArea", ""),
            "txt_file": txt_path,
            "ingredients": lines,
        })

    benchmark_path = os.path.join(output_dir, "nlp_50_recipes.json")
    with open(benchmark_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    pairs_path = os.path.join(output_dir, "semantic_similarity_pairs.json")
    with open(pairs_path, "w", encoding="utf-8") as f:
        json.dump(SEMANTIC_EVAL_PAIRS, f, indent=2)

    total_lines = sum(len(r["ingredients"]) for r in dataset)
    print(f"Built 50-recipe benchmark: {len(dataset)} recipes, {total_lines} ingredient lines.")
    print(f"Saved JSON: {benchmark_path}")
    print(f"Saved TXT directory: {recipes_txt_dir}")
    print(f"Saved {len(SEMANTIC_EVAL_PAIRS)} semantic evaluation pairs: {pairs_path}")


if __name__ == "__main__":
    build_benchmark()

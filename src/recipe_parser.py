"""
Recipe NLP Parsing Module
Uses ingredient-parser-nlp to convert raw natural language recipe lines
into clean ingredient entity names, scaled quantities, allergen tags, and
Sentence-Transformer semantic canonicalizations for open-vocabulary detection.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import re

# Import PyTorch before numpy/ingredient_parser to avoid macOS C++/OpenMP ABI segfaults.
try:
    import torch
    from transformers import AutoModel, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

import numpy as np

try:
    from ingredient_parser import parse_ingredient
    HAS_PARSER = True
except ImportError:
    HAS_PARSER = False


@dataclass
class IngredientItem:
    name: str              # Clean canonical name (e.g., "red onion")
    raw_text: str          # Original recipe line
    quantity: Optional[str] = None
    unit: Optional[str] = None
    allergens: List[str] = field(default_factory=list)
    canonical_category: Optional[str] = None


_VULGAR_FRACTIONS = {
    "¼": 0.25, "½": 0.5, "¾": 0.75,
    "⅓": 1 / 3, "⅔": 2 / 3,
    "⅛": 0.125, "⅜": 0.375, "⅝": 0.625, "⅞": 0.875,
}

# Explicit ingredient keyword taxonomy using whole-word regexes to avoid false hits
# such as "eggplant" -> eggs or "butternut" -> dairy/nuts.
ALLERGEN_TAXONOMY: Dict[str, List[str]] = {
    "dairy": [
        "milk", "cheese", "mozzarella", "cheddar", "parmesan", "parmigiano",
        "butter", "cream", "yogurt", "ricotta", "feta", "brie", "gouda",
        "whey", "ghee", "half-and-half", "buttermilk", "sour cream",
    ],
    "gluten": [
        "wheat", "flour", "pasta", "spaghetti", "penne", "fettuccine",
        "linguine", "macaroni", "noodles", "bread", "breadcrumbs", "panko",
        "barley", "rye", "couscous", "tortilla", "soy sauce",
    ],
    "eggs": ["egg", "eggs", "egg yolk", "egg white", "mayonnaise"],
    "nuts": [
        "almond", "almonds", "walnut", "walnuts", "pecan", "pecans",
        "cashew", "cashews", "pistachio", "pistachios", "hazelnut", "hazelnuts",
        "pine nut", "pine nuts", "macadamia", "chestnut", "pesto",
    ],
    "peanuts": ["peanut", "peanuts", "peanut butter", "peanut oil"],
    "soy": ["soy", "soybean", "tofu", "tempeh", "edamame", "miso", "tamari", "soy sauce"],
    "fish": ["salmon", "tuna", "cod", "tilapia", "trout", "anchovy", "anchovies", "fish sauce"],
    "shellfish": ["shrimp", "prawn", "crab", "lobster", "clam", "mussel", "oyster", "scallop"],
    "sesame": ["sesame", "sesame oil", "sesame seeds", "tahini"],
}

_ALLERGEN_PATTERNS: Dict[str, re.Pattern] = {
    allergen: re.compile(r"\b(?:" + "|".join(re.escape(kw) for kw in keywords) + r")\b", re.IGNORECASE)
    for allergen, keywords in ALLERGEN_TAXONOMY.items()
}


def detect_allergens(name: str, raw_text: str = "") -> List[str]:
    """Identifies standard dietary allergens present in an ingredient name or line."""
    # Check cleaned name first; fallback to raw_text only if needed, excluding prep false positives
    haystack = f"{name} {raw_text}".strip()
    found = [allergen for allergen, pat in _ALLERGEN_PATTERNS.items() if pat.search(haystack)]
    return found


def _parse_single_number(token: str) -> Optional[float]:
    """Parses an integer, decimal, mixed fraction, or vulgar fraction into a float."""
    token = token.strip()
    if not token:
        return None
    for ch, val in _VULGAR_FRACTIONS.items():
        if ch in token:
            prefix = token.replace(ch, "").strip()
            base = float(prefix) if prefix else 0.0
            return base + val

    parts = token.split()
    total = 0.0
    try:
        for part in parts:
            if "/" in part:
                num, den = part.split("/", 1)
                total += float(num) / float(den)
            else:
                total += float(part)
        return total
    except (ValueError, ZeroDivisionError):
        return None


def _format_number(val: float) -> str:
    """Formats a scaled numeric quantity cleanly without noisy trailing zeros."""
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def scale_quantity(qty_str: Optional[str], scale_factor: float) -> Optional[str]:
    """Scales a parsed quantity string (supports fractions and ranges like '2-3')."""
    if qty_str is None or abs(scale_factor - 1.0) < 1e-6:
        return qty_str

    text = str(qty_str).strip()
    if "-" in text:
        bounds = text.split("-", 1)
        low = _parse_single_number(bounds[0])
        high = _parse_single_number(bounds[1])
        if low is not None and high is not None:
            return f"{_format_number(low * scale_factor)}-{_format_number(high * scale_factor)}"

    val = _parse_single_number(text)
    if val is None:
        return qty_str
    return _format_number(val * scale_factor)


def clean_text_heuristically(line: str) -> str:
    """Fallback rule-based cleaner if parser is unavailable or returns empty."""
    # Strip leading numbers/fractions and standard units
    text = re.sub(r"^[\d\s/.,\-\u00BC-\u00BE\u2150-\u215E]+", "", line).strip()
    common_units = [
        "cups", "cup", "tablespoons", "tablespoon", "tbsp", "teaspoons", "teaspoon", "tsp",
        "ounces", "ounce", "oz", "pounds", "pound", "lbs", "lb", "grams", "gram", "g",
        "cloves", "clove", "cans", "can", "bunch", "bunches", "heads", "head", "pieces", "piece"
    ]
    tokens = text.split()
    if tokens and tokens[0].lower() in common_units:
        tokens = tokens[1:]
    # Remove preparation modifiers after commas
    cleaned = " ".join(tokens).split(",")[0].strip().lower()
    return cleaned if cleaned else line.strip().lower()


def parse_recipe_line(line: str, scale_factor: float = 1.0) -> Optional[IngredientItem]:
    """Parses a single ingredient line into an IngredientItem with scaling and allergen tags."""
    line = line.strip()
    if not line:
        return None

    clean_name = None
    qty = None
    unit = None

    if HAS_PARSER:
        try:
            parsed = parse_ingredient(line)
            if parsed.name and len(parsed.name) > 0:
                clean_name = parsed.name[0].text.strip().lower()
            if parsed.amount and len(parsed.amount) > 0:
                raw_qty = str(parsed.amount[0].quantity).strip()
                raw_unit = str(parsed.amount[0].unit).strip()
                qty = raw_qty if raw_qty else None
                unit = raw_unit if raw_unit else None
        except Exception:
            clean_name = None

    if not clean_name:
        clean_name = clean_text_heuristically(line)

    qty = scale_quantity(qty, scale_factor)
    allergens = detect_allergens(clean_name, line)
    return IngredientItem(
        name=clean_name,
        raw_text=line,
        quantity=qty,
        unit=unit,
        allergens=allergens,
    )


def parse_recipe_text(
    text: str,
    scale_factor: float = 1.0,
    user_allergens: Optional[List[str]] = None,
    exclude_allergens: bool = False,
) -> List[IngredientItem]:
    """
    Parses multiline recipe text and returns deduplicated IngredientItem objects.
    Optionally scales quantities and filters/flags ingredients matching user_allergens.
    """
    items: List[IngredientItem] = []
    seen_names = set()
    normalized_user_allergens = {a.strip().lower() for a in (user_allergens or []) if a.strip()}

    for raw_line in text.strip().split("\n"):
        line = raw_line.strip()
        if (
            not line
            or line.startswith("#")
            or line.startswith("//")
            or line.lower().startswith("ingredient")
            or line.endswith(":")
        ):
            continue

        parsed_item = parse_recipe_line(line, scale_factor=scale_factor)
        if not parsed_item or not parsed_item.name:
            continue

        if normalized_user_allergens:
            matched = [a for a in parsed_item.allergens if a in normalized_user_allergens]
            parsed_item.allergens = matched
            if exclude_allergens and matched:
                continue

        if parsed_item.name not in seen_names:
            items.append(parsed_item)
            seen_names.add(parsed_item.name)

    return items


COMMON_FOOD_ALIASES = {
    "crushed tomatoes": ["canned crushed tomatoes", "canned tomatoes", "marinara pasta sauce jar", "tomato sauce glass jar", "crushed tomatoes"],
    "tomato sauce": ["tomato sauce glass jar", "marinara pasta sauce jar", "canned tomatoes"],
    "tomatoes": ["fresh tomatoes", "red tomato", "canned tomatoes", "roma tomatoes"],
    "red onion": ["red onion", "purple onion", "whole red onion"],
    "yellow onion": ["yellow onion", "whole onion"],
    "green onion": ["green onions", "scallions", "bunch of green onions"],
    "onion": ["red onion", "yellow onion", "whole onion"],
    "garlic": ["garlic bulb", "head of garlic", "garlic cloves", "whole garlic"],
    "fresh garlic": ["garlic bulb", "head of garlic", "garlic cloves"],
    "fresh basil": ["fresh basil leaves", "bunch of basil", "basil leaves"],
    "basil": ["fresh basil leaves", "bunch of basil", "basil leaves"],
    "mozzarella cheese": ["mozzarella cheese", "shredded mozzarella", "mozzarella"],
    "cheese": ["mozzarella cheese", "cheddar cheese"],
    "spaghetti": ["box of spaghetti", "spaghetti pasta box", "box of pasta", "dry spaghetti"],
    "spaghetti pasta": ["box of spaghetti", "spaghetti pasta box", "box of pasta"],
    "pasta": ["box of spaghetti", "spaghetti pasta box", "box of pasta"],
    "olive oil": ["bottle of olive oil", "olive oil"],
    "black pepper": ["black pepper container", "ground black pepper"],
    "salt": ["salt container", "salt shaker"],
    "butter": ["stick of butter", "butter package", "unsalted butter"],
    "milk": ["milk carton", "milk jug", "bottle of milk"],
    "eggs": ["egg carton", "dozen eggs"],
    "bread": ["loaf of bread", "sliced bread bag"],
    "bell pepper": ["red bell pepper", "green bell pepper", "bell pepper"],
    "carrot": ["carrots", "bag of carrots", "whole carrot"],
    "potato": ["potatoes", "russet potato", "bag of potatoes"],
    "chicken breast": ["chicken breast package", "raw chicken"],
    "flour": ["bag of flour", "all-purpose flour"],
    "rice": ["bag of rice", "white rice"],
}


class SemanticCanonicalizer:
    """
    Maps arbitrary ingredient descriptions to canonical grocery categories using
    Sentence-Transformer embeddings (all-MiniLM-L6-v2) with lexical fallback.
    """

    MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, categories: Optional[List[str]] = None):
        self.categories = categories or list(COMMON_FOOD_ALIASES.keys())
        self._tokenizer = None
        self._model = None
        self._backend_checked = False
        self._category_embeddings: Optional[np.ndarray] = None

    def _ensure_model(self) -> bool:
        """Lazily loads locally cached all-MiniLM-L6-v2 if available."""
        if self._backend_checked:
            return self._model is not None
        self._backend_checked = True
        if not HAS_TRANSFORMERS:
            return False
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID, local_files_only=True)
            self._model = AutoModel.from_pretrained(self.MODEL_ID, local_files_only=True)
            self._model.eval()
            self._category_embeddings = self._encode(self.categories)
            return True
        except Exception:
            self._model = None
            return False

    def _encode(self, texts: List[str]) -> np.ndarray:
        """Mean-pooled L2-normalized MiniLM embeddings."""
        inputs = self._tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            summed = (outputs.last_hidden_state * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            emb = summed / counts
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb.cpu().numpy()

    @staticmethod
    def _lexical_similarity(a: str, b: str) -> float:
        """Fallback token + character 3-gram cosine similarity when transformers are absent."""
        def ngrams(s: str) -> set:
            s_norm = f" {s.lower().strip()} "
            grams = {s_norm[i:i + 3] for i in range(max(len(s_norm) - 2, 1))}
            grams.update(s.lower().split())
            return grams

        ga, gb = ngrams(a), ngrams(b)
        if not ga or not gb:
            return 0.0
        return len(ga & gb) / float(np.sqrt(len(ga) * len(gb)))

    def similarity(self, text_a: str, text_b: str) -> float:
        """Computes semantic similarity in [0, 1] between two ingredient phrases."""
        a, b = text_a.lower().strip(), text_b.lower().strip()
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0
        if self._ensure_model():
            vecs = self._encode([a, b])
            return float(np.clip(np.dot(vecs[0], vecs[1]), 0.0, 1.0))
        return self._lexical_similarity(a, b)

    def canonicalize(self, name: str, threshold: float = 0.65) -> Tuple[Optional[str], float]:
        """Returns (canonical_category, score) if similarity >= threshold, else (None, best_score)."""
        name_clean = name.lower().strip()
        if name_clean in self.categories:
            return name_clean, 1.0

        if self._ensure_model() and self._category_embeddings is not None:
            q_vec = self._encode([name_clean])[0]
            scores = self._category_embeddings @ q_vec
            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])
            best_cat = self.categories[best_idx]
        else:
            scored = [(cat, self._lexical_similarity(name_clean, cat)) for cat in self.categories]
            best_cat, best_score = max(scored, key=lambda pair: pair[1])

        if best_score >= threshold:
            return best_cat, best_score
        return None, best_score


_CANONICALIZER: Optional[SemanticCanonicalizer] = None


def get_canonicalizer() -> SemanticCanonicalizer:
    """Returns a process-wide cached SemanticCanonicalizer instance."""
    global _CANONICALIZER
    if _CANONICALIZER is None:
        _CANONICALIZER = SemanticCanonicalizer()
    return _CANONICALIZER


def canonicalize_ingredient(name: str, threshold: float = 0.65) -> Tuple[Optional[str], float]:
    """Maps an ingredient name to its nearest canonical grocery category."""
    return get_canonicalizer().canonicalize(name, threshold=threshold)


_NON_ENTITY_MODIFIERS = {
    "red", "green", "yellow", "white", "purple", "black", "brown",
    "fresh", "dried", "dry", "ground", "chopped", "diced", "sliced",
    "shredded", "minced", "whole", "raw", "frozen", "canned", "crushed",
    "large", "medium", "small",
}


def get_visual_aliases(name: str, use_semantic: bool = True) -> List[str]:
    """
    Expands an ingredient name into visual recognition prompts for CLIP / YOLO-World.
    Uses exact lookup first, then Sentence-Transformer semantic canonicalization, then heuristics.
    """
    name_clean = name.lower().strip()
    if name_clean in COMMON_FOOD_ALIASES:
        return COMMON_FOOD_ALIASES[name_clean]

    aliases = [name_clean]

    if use_semantic:
        matched_cat, _ = canonicalize_ingredient(name_clean, threshold=0.65)
        if matched_cat and matched_cat in COMMON_FOOD_ALIASES:
            aliases.extend(COMMON_FOOD_ALIASES[matched_cat])

    # Generate heuristic variations: full name + non-modifier root noun
    words = name_clean.split()
    if len(words) > 1:
        if words[-1] not in _NON_ENTITY_MODIFIERS:
            aliases.append(words[-1])
        if words[0] not in _NON_ENTITY_MODIFIERS and len(words) == 2 and words[-1] in {"beans", "peppers", "onions"}:
            # Skip splitting compound nouns where first word is only a color/attribute
            pass

    if not name_clean.startswith(("a ", "an ", "the ")) and not words[-1].endswith("s"):
        article = "an " if name_clean[0] in "aeiou" else "a "
        aliases.append(f"{article}{name_clean}")

    # Deduplicate while preserving order
    seen = set()
    result = []
    for a in aliases:
        if a not in seen:
            result.append(a)
            seen.add(a)
    return result


def load_recipe_file(
    filepath: str,
    scale_factor: float = 1.0,
    user_allergens: Optional[List[str]] = None,
    exclude_allergens: bool = False,
) -> List[IngredientItem]:
    """Loads a recipe from a text file with optional scaling and allergen filtering."""
    with open(filepath, "r", encoding="utf-8") as f:
        return parse_recipe_text(
            f.read(),
            scale_factor=scale_factor,
            user_allergens=user_allergens,
            exclude_allergens=exclude_allergens,
        )


if __name__ == "__main__":
    sample = """
    2 cups shredded mozzarella cheese, chilled
    1 red onion, finely chopped
    3 cloves fresh garlic, minced
    1 can crushed tomatoes (28 oz)
    1 bunch fresh basil leaves
    1/2 lb spaghetti pasta
    """
    parsed = parse_recipe_text(sample)
    print("=== Parsed Recipe Ingredients ===")
    for item in parsed:
        print(f" -> Name: '{item.name}' | Qty: {item.quantity} {item.unit} | Raw: '{item.raw_text}'")

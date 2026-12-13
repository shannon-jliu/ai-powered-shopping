"""
Unit tests for recipe NLP parser
"""

import unittest
from src.recipe_parser import (
    canonicalize_ingredient,
    detect_allergens,
    get_canonicalizer,
    get_visual_aliases,
    parse_recipe_line,
    parse_recipe_text,
    scale_quantity,
)


class TestRecipeParser(unittest.TestCase):

    def test_single_line_extraction(self):
        line = "2 cups shredded mozzarella cheese, chilled"
        item = parse_recipe_line(line)
        self.assertIsNotNone(item)
        self.assertIn("mozzarella", item.name)
        self.assertIn("dairy", item.allergens)

    def test_vegetable_extraction(self):
        line = "1 medium yellow onion, diced"
        item = parse_recipe_line(line)
        self.assertIsNotNone(item)
        self.assertIn("onion", item.name)

    def test_can_packaging_extraction(self):
        line = "1 can crushed tomatoes"
        item = parse_recipe_line(line)
        self.assertIsNotNone(item)
        self.assertIn("tomatoes", item.name)

    def test_multiline_recipe(self):
        recipe = """
        Ingredients:
        1 lb pasta
        2 tbsp olive oil
        3 cloves garlic
        """
        items = parse_recipe_text(recipe)
        self.assertEqual(len(items), 3)
        names = [item.name for item in items]
        self.assertTrue(any("pasta" in n for n in names))
        self.assertTrue(any("olive oil" in n for n in names))
        self.assertTrue(any("garlic" in n for n in names))

    def test_portion_scaling(self):
        self.assertEqual(scale_quantity("1/2", 2.0), "1")
        self.assertEqual(scale_quantity("2", 1.5), "3")
        self.assertEqual(scale_quantity("2-3", 2.0), "4-6")

        item = parse_recipe_line("1/2 lb spaghetti pasta", scale_factor=3.0)
        self.assertEqual(item.quantity, "1.5")

    def test_allergen_tagging_and_exclusion(self):
        # Word-boundary precision: eggplant / butternut should not trigger eggs / nuts
        self.assertEqual(detect_allergens("eggplant"), [])
        self.assertEqual(detect_allergens("butternut squash"), [])
        self.assertIn("dairy", detect_allergens("mozzarella cheese"))
        self.assertIn("gluten", detect_allergens("spaghetti pasta"))

        recipe = """
        1 cup mozzarella cheese
        1 box spaghetti
        1 red onion
        """
        flagged = parse_recipe_text(recipe, user_allergens=["dairy"])
        self.assertEqual(len(flagged), 3)
        cheese = next(i for i in flagged if "mozzarella" in i.name)
        spaghetti = next(i for i in flagged if "spaghetti" in i.name)
        self.assertEqual(cheese.allergens, ["dairy"])
        self.assertEqual(spaghetti.allergens, [])

        filtered = parse_recipe_text(recipe, user_allergens=["dairy"], exclude_allergens=True)
        self.assertEqual(len(filtered), 2)
        self.assertFalse(any("mozzarella" in i.name for i in filtered))

    def test_semantic_canonicalization(self):
        canon = get_canonicalizer()
        sim_syn = canon.similarity("roma tomatoes", "tomatoes")
        sim_unrelated = canon.similarity("roma tomatoes", "olive oil")
        self.assertGreater(sim_syn, sim_unrelated)

        cat, score = canonicalize_ingredient("roma tomatoes", threshold=0.60)
        self.assertIsNotNone(cat)
        self.assertIn("tomato", cat)
        self.assertGreaterEqual(score, 0.60)

        aliases = get_visual_aliases("roma tomatoes")
        self.assertIn("roma tomatoes", aliases)
        self.assertTrue(any("tomato" in a for a in aliases))


if __name__ == "__main__":
    unittest.main()

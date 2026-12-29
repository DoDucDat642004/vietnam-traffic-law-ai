"""Focused regression checks for the extracted deterministic registries."""
import unittest

from src.rag.legal_reference_anchors import known_reference_specs
from src.rag.source_chunk_anchors import SOURCE_CHUNK_ANCHORS


class AnchorRegistryTest(unittest.TestCase):
    def test_source_registry_is_immutable_and_ordered(self):
        self.assertIsInstance(SOURCE_CHUNK_ANCHORS, tuple)
        self.assertTrue(SOURCE_CHUNK_ANCHORS)
        for needles, ids, reason, boost, _modality in SOURCE_CHUNK_ANCHORS:
            self.assertIsInstance(needles, tuple)
            self.assertIsInstance(ids, tuple)
            self.assertTrue(needles and ids and reason and boost > 0)
        self.assertEqual(SOURCE_CHUNK_ANCHORS[0][2], "known_chunk_plate_color_state")

    def test_references_are_query_specific(self):
        relevant = known_reference_specs("vuot den do o to")
        self.assertTrue(any(row[2] == "known_ref_red_light_car_penalty" for row in relevant))
        self.assertEqual(known_reference_specs("unrelated query"), [])

    def test_reference_lookup_returns_independent_results(self):
        a = known_reference_specs("17 tuoi o to")
        b = known_reference_specs("17 tuoi o to")
        self.assertIsNot(a, b)
        self.assertEqual(a, b)
        self.assertTrue(a)


if __name__ == "__main__":
    unittest.main()

"""Offline checks for pcr_simple on templates in either orientation."""

import random
import unittest

from Bio.Seq import Seq
from biomni.tool.molecular_biology import pcr_simple


def reverse_complement(sequence):
    return str(Seq(sequence).reverse_complement())


class PcrSimpleOrientationTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        self.template = "".join(rng.choice("ACGT") for _ in range(1000))
        self.forward_primer = self.template[100:120]
        self.reverse_primer = reverse_complement(self.template[300:320])
        self.amplicon = self.template[100:320]

    def assert_single_product(self, template, circular):
        result = pcr_simple(template, self.forward_primer, self.reverse_primer, circular=circular)
        self.assertTrue(result["success"], result.get("message"))
        self.assertEqual(len(result["products"]), 1)
        product = result["products"][0]
        self.assertEqual(product["size"], len(self.amplicon))
        self.assertEqual(product["sequence"], self.amplicon)
        return product

    def test_forward_template(self):
        for circular in (False, True):
            with self.subTest(circular=circular):
                product = self.assert_single_product(self.template, circular)
                self.assertEqual(product["forward_position"], 100)
                self.assertEqual(product["reverse_position"], 300)

    def test_reverse_complement_template(self):
        template = reverse_complement(self.template)
        for circular in (False, True):
            with self.subTest(circular=circular):
                product = self.assert_single_product(template, circular)
                self.assertEqual(product["strand"], "-")
                self.assertEqual(product["forward_position"], 1000 - 120)
                self.assertEqual(product["reverse_position"], 1000 - 320)

    def test_amplicon_across_origin_of_circular_template(self):
        # Rotate the template so the amplicon spans the end and the start.
        rotated = self.template[210:] + self.template[:210]
        for template in (rotated, reverse_complement(rotated)):
            with self.subTest(reverse_complement=template != rotated):
                self.assert_single_product(template, True)
                linear = pcr_simple(template, self.forward_primer, self.reverse_primer, circular=False)
                self.assertFalse(linear["success"])


if __name__ == "__main__":
    unittest.main()

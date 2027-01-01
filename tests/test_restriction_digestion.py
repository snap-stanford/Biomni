"""Offline regression tests for 0-based restriction cut coordinates and digestion fragments."""

import unittest

from Bio import Restriction
from Bio.Seq import Seq
from biomni.tool.molecular_biology import (
    digest_sequence,
    find_restriction_enzymes,
    find_restriction_sites,
)


class RestrictionDigestionCoordinateTest(unittest.TestCase):
    def test_linear_single_digest_matches_biopython_catalyze(self):
        cases = [
            ("EcoRI", "AAAGAATTCTTT", [4]),
            ("EcoRV", "AAAGATATCTTT", [6]),
            ("PstI", "AAACTGCAGTTT", [8]),
            ("BsaI", "AAAGGTCTCACGTACTTT", [10]),
            ("BsaI", "AAACGTACGTGAGACCTTT", [5]),
        ]
        for enzyme_name, seq_str, expected_cuts in cases:
            with self.subTest(enzyme=enzyme_name, seq=seq_str):
                result = digest_sequence(seq_str, [enzyme_name], is_circular=False)
                self.assertEqual(result["digestion_info"]["cut_positions"], expected_cuts)

                enzyme_obj = getattr(Restriction, enzyme_name)
                expected_fragments = sorted(
                    (str(f) for f in enzyme_obj.catalyze(Seq(seq_str), linear=True)),
                    key=len,
                    reverse=True,
                )
                actual_fragments = [f["fragment"] for f in result["fragments"]]
                self.assertEqual(actual_fragments, expected_fragments)

                for frag in result["fragments"]:
                    self.assertEqual(seq_str[frag["start"] : frag["end"]], frag["fragment"])
                    self.assertEqual(frag["length"], len(frag["fragment"]))

    def test_linear_double_digest(self):
        # EcoRI (G^AATTC) cuts at 0-based index 4; BamHI (G^GATCC) cuts at 0-based index 13.
        seq_str = "AAAGAATTCCCCGGATCCTTT"
        result = digest_sequence(seq_str, ["EcoRI", "BamHI"], is_circular=False)
        self.assertEqual(result["digestion_info"]["cut_positions"], [4, 13])
        self.assertEqual(result["digestion_info"]["number_of_fragments"], 3)

        by_start = sorted(result["fragments"], key=lambda f: f["start"])
        self.assertEqual([f["fragment"] for f in by_start], ["AAAG", "AATTCCCCG", "GATCCTTT"])
        self.assertEqual([(f["start"], f["end"]) for f in by_start], [(0, 4), (4, 13), (13, 21)])

    def test_circular_digest_across_origin_matches_biopython_catalyze(self):
        # EcoRI site G^AATTC spans the circular junction (G at index 10, AATTC at 0..4).
        # Biopython search() returns 1-based [1], which is 0-based cut index 0.
        seq_str = "AATTCAAAAAG"
        result = digest_sequence(seq_str, ["EcoRI"], is_circular=True)
        self.assertEqual(result["digestion_info"]["cut_positions"], [0])
        self.assertEqual(result["digestion_info"]["number_of_fragments"], 1)
        expected = [str(f) for f in Restriction.EcoRI.catalyze(Seq(seq_str), linear=False)]
        self.assertEqual([f["fragment"] for f in result["fragments"]], expected)
        self.assertEqual(result["fragments"][0]["start"], 0)
        self.assertEqual(result["fragments"][0]["end"], len(seq_str))
        self.assertFalse(result["fragments"][0]["is_wrapped"])

    def test_circular_multi_cut_digest_matches_biopython_catalyze(self):
        seq_str = "CGTCTCAAAAACGTCTCAAAAA"
        result = digest_sequence(seq_str, ["BsmBI"], is_circular=True)
        self.assertEqual(result["digestion_info"]["cut_positions"], [7, 18])
        expected = sorted(str(f) for f in Restriction.BsmBI.catalyze(Seq(seq_str), linear=False))
        actual = sorted(f["fragment"] for f in result["fragments"])
        self.assertEqual(actual, expected)

    def test_digest_sequence_accepts_single_enzyme_string(self):
        seq_str = "AAAGAATTCTTT"
        res_str = digest_sequence(seq_str, "EcoRI", is_circular=False)
        res_list = digest_sequence(seq_str, ["EcoRI"], is_circular=False)
        self.assertEqual(res_str["digestion_info"], res_list["digestion_info"])
        self.assertEqual(res_str["fragments"], res_list["fragments"])

    def test_find_restriction_sites_returns_zero_based_coordinates(self):
        linear_res = find_restriction_sites("AAAGAATTCTTT", ["EcoRI"], is_circular=False)
        self.assertEqual(linear_res["restriction_sites"]["EcoRI"]["sites"], [4])

        circ_res = find_restriction_sites("AATTCAAAAAG", ["EcoRI"], is_circular=True)
        self.assertEqual(circ_res["restriction_sites"]["EcoRI"]["sites"], [0])

    def test_find_restriction_enzymes_returns_zero_based_coordinates(self):
        res = find_restriction_enzymes("AAAGAATTCTTT", is_circular=False)
        self.assertEqual(res["enzyme_sites"]["EcoRI"], [4])


if __name__ == "__main__":
    unittest.main()

from decimal import Decimal as D
import unittest

from scripts.check_gate_validation import REFERENCE, evaluate, read_results


class GateValidationTests(unittest.TestCase):
    def test_archived_decision(self):
        table = read_results(REFERENCE)
        eligible, best = evaluate(table)
        self.assertEqual(eligible, [])
        self.assertEqual(best, ("Filtering", D("0.5")))

    def test_boundary_is_inclusive(self):
        table = read_results(REFERENCE)
        psnr, lpips, _ = table["Original gate", D(0)]
        key = ("Filtering", D(2))
        table[key] = psnr - D("0.05"), lpips + D("0.002"), D(1)
        self.assertEqual(evaluate(table)[0], [key])

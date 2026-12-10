"""Protect row/column semantics when interpreting the crossplay matrix."""
import unittest

from scripts.report_hsp_checks import matrix_summary


class CrossplaySummaryTest(unittest.TestCase):
    def test_row_and_column_baselines_are_distinct_and_unclipped(self):
        report = matrix_summary([[100, 120], [10, 50]], [[1, 1], [0.5, 1]], [7, 12])
        self.assertEqual(report["column_retention"], [[1, 2.4], [0.1, 1]])
        self.assertEqual(report["row_retention"], [[1, 1.2], [0.2, 1]])
        self.assertEqual(report["priority_retest_cells"], 1)
        self.assertEqual(report["priority_pairs"][0]["teammate"], 12)
        self.assertEqual(report["priority_pairs"][0]["partner"], 7)
        self.assertEqual(report["off_diagonal_mean_return"], 65)

    def test_zero_diagonal_is_not_silently_normalized(self):
        with self.assertRaisesRegex(ValueError, "Positive diagonal"):
            matrix_summary([[0, 20], [40, 40]], [[0, 1], [1, 1]], [7, 12])


if __name__ == "__main__":
    unittest.main()

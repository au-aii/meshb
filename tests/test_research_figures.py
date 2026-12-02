import unittest
import numpy as np
from scripts.plot_research_figures import confusion


class ResearchFigureTests(unittest.TestCase):
    def test_positive_is_constraint_violation_and_matrix_orientation(self):
        r=confusion([2,2,0,0],[2,0,2,0],1)
        self.assertEqual(r['matrix'],[[1,1],[1,1]])
        self.assertEqual(r['precision'],.5)
        self.assertEqual(r['recall'],.5)

    def test_boundary_equal_to_cap_is_not_positive(self):
        r=confusion([.154,.2],[.154,.1])
        self.assertEqual(r['matrix'],[[0,1],[0,1]])
        self.assertIsNone(r['precision'])
        self.assertEqual(r['recall'],0)

    def test_perfect_precision_can_hide_false_negatives(self):
        r=confusion([2,2,0],[2,0,0],1)
        self.assertEqual(r['precision'],1)
        self.assertEqual(r['recall'],.5)
        self.assertEqual(r['fn'],1)

    def test_counts_sum_to_number_of_queries(self):
        r=confusion(np.arange(48),np.arange(48)[::-1],24)
        self.assertEqual(sum(map(sum,r['matrix'])),48)


if __name__=='__main__':unittest.main()

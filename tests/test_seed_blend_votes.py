"""Check inclusive independent member cutoffs, absent alerts and eligible selection."""
# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np
from scripts.vote_seed_blends import combine, select_rule


class SeedBlendVotesTests(unittest.TestCase):
    def test_each_member_uses_its_own_inclusive_cutoff_and_none_disables_alerts(self):
        a,b,c,cat = [np.array(v) for v in [[.8,.4,0], [.4,.8,0], [.6,.6,0], [0,0,0]]]
        expected = np.array([2, 2, 0], dtype=float)
        cutoffs = [.75*a[0], .75*b[1], .75*c[0]]
        votes = combine(a,b,c,cat,'majority',member_thresholds=cutoffs)
        np.testing.assert_array_equal(votes,expected)
        np.testing.assert_array_equal(votes>=2,[1,1,0])
        np.testing.assert_array_equal(votes>=3,[0,0,0])
        np.testing.assert_array_equal(combine(a,b,c,cat,'unanimous',member_thresholds=[None,*cutoffs[1:]]),[1,2,0])
        np.testing.assert_array_equal(combine(a,b,c,cat,'forest_only',member_thresholds=[]),a)

    def test_selection_rejects_budget_breach_and_prefers_reference_on_ties(self):
        config={'rules':['forest_only','majority','unanimous'],'false_positive_target':.001}
        points={'forest_only':{'recall':.8,'fp':1,'false_positive_rate':.0001},
            'majority':{'recall':.9,'fp':20,'false_positive_rate':.002},
            'unanimous':{'recall':.8,'fp':1,'false_positive_rate':.0001}}
        self.assertEqual(select_rule(points,config),'forest_only')

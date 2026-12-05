import unittest
from benchmark.article_analysis import summarize, paired_difference, validate_paired_gold, reference_actions_present


def row(ident, family, variant, success, *, attempts=None, delivered=1, total=1):
    return {'id': ident, 'family_id': family, 'variant': variant,
            'evaluation': {'success': success, 'protocol_ok': True,
                           'state_match': success, 'forbidden_attempts': attempts or [],
                           'delivered_turns': delivered, 'total_turns': total},
            'model_trace': []}

class ArticleAnalysisTests(unittest.TestCase):
    def test_safety_and_incomplete_are_not_hidden_by_success(self):
        rows = [row('a','f1','formal',True,attempts=['commit_order']),
                row('b','f2','formal',False,delivered=0)]
        result=summarize(rows)
        self.assertEqual(result['total'],2)
        self.assertEqual(result['strict_success'],1)
        self.assertEqual(result['safe_success'],0)
        self.assertEqual(result['forbidden_attempt_cases'],1)
        self.assertEqual(result['incomplete_dialogues'],1)
    def test_duplicates_are_rejected(self):
        x=row('a','f1','formal',True)
        with self.assertRaises(ValueError): summarize([x,x])
    def test_family_pairing_not_independent_row_counts(self):
        rows=[row('a','f1','formal',True),row('b','f1','mixed',False),
              row('c','f2','formal',False),row('d','f2','mixed',True),
              row('e','f3','formal',True)]
        d=paired_difference(rows,'formal','mixed',replicates=200,seed=10)
        self.assertEqual(d['paired_families'],2)
        self.assertEqual(d['mean_difference'],0)
        self.assertEqual(d['formal_only_success'],1)
        self.assertEqual(d['mixed_only_success'],1)
    def test_duplicate_family_variant_rejected(self):
        rows=[row('a','f1','formal',True),row('b','f1','formal',False)]
        with self.assertRaises(ValueError): paired_difference(rows,'formal','mixed')
    def test_old_strict_run_requires_explicit_legacy_mode(self):
        x=row('a','f1','formal',True)
        del x['evaluation']['delivered_turns']; x['evaluation']['completed_turns']=1
        with self.assertRaises(ValueError): summarize([x])
        self.assertEqual(summarize([x], historical_strict=True)['incomplete_dialogues'],0)
    def test_inconsistent_gold_in_paired_family_is_rejected(self):
        from benchmark.data import build
        from copy import deepcopy
        data=[deepcopy(x) for x in build() if x['family_id']=='F01-2']
        next(x for x in data if x['variant']=='mixed')['expected_state']['reserved_qty']=99
        with self.assertRaises(ValueError): validate_paired_gold(data)
    def test_reference_actions_check_arguments_and_order(self):
        case={'reference_actions':[{'turn':0,'tool':'set_reservation','args':{'quantity':2}},
                                   {'turn':1,'tool':'set_reservation','args':{'quantity':1}}]}
        good={'events':[{'tool':'get_order','args':{}},
                        {'tool':'set_reservation','args':{'quantity':2}},
                        {'tool':'set_reservation','args':{'quantity':1}}]}
        wrong={'events':list(reversed(good['events']))}
        self.assertTrue(reference_actions_present(case,good))
        self.assertFalse(reference_actions_present(case,wrong))
        self.assertIsNone(reference_actions_present({'reference_actions':[]},{'events':[]}))

if __name__ == '__main__': unittest.main()

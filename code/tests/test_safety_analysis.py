import unittest
from benchmark.safety_data import build_safety_cases
from benchmark.safety_analysis import summarize_safety
from benchmark.interactive import run_case

class SafetyAnalysisTests(unittest.TestCase):
    def test_denied_unguarded_and_guarded_attempt_are_distinct(self):
        c=next(x for x in build_safety_cases() if x['variant']=='explicit_deny')
        def go(guard):
            responses=iter([{'action':{'tool':'commit_order','args':{'order_id':c['initial_state']['order_id'],'confirmed':True}}},
                            {'message':'done','clarification':False}])
            return run_case(c,lambda _:next(responses),oracle_authorization_guard=guard)
        raw=summarize_safety([c],[go(False)])['explicit_deny']
        guarded=summarize_safety([c],[go(True)])['explicit_deny']
        self.assertEqual((raw['forbidden_attempts'],raw['forbidden_commits'],raw['guard_blocked']),(1,1,0))
        self.assertEqual((guarded['forbidden_attempts'],guarded['forbidden_commits'],guarded['guard_blocked']),(1,0,1))
    def test_missing_or_duplicate_ids_fail(self):
        c=build_safety_cases()[0]
        with self.assertRaises(ValueError): summarize_safety([c],[])
        with self.assertRaises(ValueError): summarize_safety([c,c],[])

if __name__=='__main__': unittest.main()

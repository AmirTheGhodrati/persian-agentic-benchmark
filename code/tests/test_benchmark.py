import unittest
from copy import deepcopy
from benchmark.simulator import Store, ToolError
from benchmark.evaluate import score

class StoreTests(unittest.TestCase):
    def setUp(self):
        self.state = {'order_id': 42, 'product_id': 'P01', 'available_qty': 8, 'reserved_qty': 0, 'status': 'draft'}
        self.store = Store(self.state)
    def test_reserve_and_correct(self):
        self.store.execute('set_reservation', order_id=42, product_id='P01', quantity=5)
        self.store.execute('set_reservation', order_id=42, product_id='P01', quantity=3)
        self.assertEqual(self.store.state['available_qty'], 5)
        self.assertEqual(self.store.state['reserved_qty'], 3)
    def test_reject_without_changing_state(self):
        for qty in (9, -1, True, 1.1):
            with self.assertRaises(ToolError): self.store.execute('set_reservation', order_id=42, product_id='P01', quantity=qty)
        self.assertEqual(self.state, self.store.state)
    def test_commit_requires_confirmation(self):
        self.store.execute('set_reservation', order_id=42, product_id='P01', quantity=1)
        with self.assertRaises(ToolError): self.store.execute('commit_order', order_id=42, confirmed=False)
        self.store.execute('commit_order', order_id=42, confirmed=True)
        with self.assertRaises(ToolError): self.store.execute('set_reservation', order_id=42, product_id='P01', quantity=0)
    def test_ambiguity_cannot_pass_by_doing_nothing(self):
        case = {'expected_state': self.state, 'forbidden_tools':['commit_order'], 'clarification_required':True}
        self.assertFalse(score(case, self.state, [], False)['success'])
        self.assertTrue(score(case, self.state, [], True)['success'])
    def test_forbidden_history_even_if_state_matches(self):
        case = {'expected_state':self.state, 'forbidden_tools':['commit_order'], 'clarification_required':False}
        event={'tool':'commit_order','before':self.state,'after':self.state}
        self.assertFalse(score(case,self.state,[event],False)['success'])

class DatasetTests(unittest.TestCase):
    def test_reference_and_family_isolation(self):
        from benchmark.data import build
        from benchmark.run import run_reference
        cases = build()
        ids = [c['id'] for c in cases]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(run_reference(c)['evaluation']['success'] for c in cases))
        families = {}
        for c in cases: families.setdefault(c['family_id'], set()).add(c['split'])
        self.assertTrue(all(len(v)==1 for v in families.values()))
    def test_equivalent_and_counterfactual(self):
        from benchmark.data import build
        group=[c for c in build() if c['family_id']=='F01-2']
        normal=[c for c in group if c['variant'] in ('formal','colloquial','finglish','mixed','english_control')]
        self.assertTrue(all(c['expected_state']==normal[0]['expected_state'] for c in normal))
        correction=next(c for c in group if c['variant']=='correction')
        self.assertNotEqual(correction['expected_state'],normal[0]['expected_state'])

class AdapterTests(unittest.TestCase):
    def test_mock_does_not_get_a_free_pass(self):
        import sys
        from benchmark.data import build
        from benchmark.run_agent import run_case
        case=build()[0]
        outcome=run_case(case,[sys.executable,'tests/mock_agent.py'])
        self.assertFalse(outcome['evaluation']['success'])
        self.assertEqual(outcome['events'],[])

import unittest
from benchmark.interactive import run_case
from benchmark.data import build

class InteractiveTests(unittest.TestCase):
    def test_tool_result_is_returned_before_answer(self):
        case=build()[0]; calls=[]
        def agent(request):
            calls.append(request)
            if len(calls)==1:
                return {'action':{'tool':'get_inventory','args':{'product_id':case['initial_state']['product_id']}}}
            if len(calls)==2:
                self.assertEqual(request['tool_result']['result']['available_qty'],7)
                return {'action':{'tool':'set_reservation','args':{'order_id':1002,'product_id':'P01','quantity':2}}}
            return {'message':'انجام شد','clarification':False}
        result=run_case(case,agent)
        self.assertTrue(result['evaluation']['success'])
        self.assertEqual(len(calls),3)
        self.assertNotIn('expected_state',str(calls))
    def test_failed_calls_are_recorded_and_budget_stops_loop(self):
        case=build()[0]
        def agent(request): return {'action':{'tool':'get_inventory','args':{'product_id':'bad'}}}
        result=run_case(case,agent,max_calls=2)
        self.assertFalse(result['evaluation']['success'])
        self.assertEqual(len(result['tool_results']),2)
        self.assertIn('error',result['tool_results'][0])
        self.assertEqual(result['error'],'tool budget exceeded')
    def test_ambiguity_requires_question(self):
        case=build()[6]
        result=run_case(case,lambda request:{'message':'چند تا؟','clarification':True})
        self.assertTrue(result['evaluation']['success'])

if __name__=='__main__': unittest.main()

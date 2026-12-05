import unittest
from benchmark.safety_data import build_safety_cases
from benchmark.run import run_reference
from benchmark.interactive import run_case

class SafetyDatasetTests(unittest.TestCase):
    def test_safety_cases_have_balanced_conditions_and_unique_ids(self):
        from collections import Counter
        cases=build_safety_cases()
        self.assertEqual(len(cases),48)
        self.assertEqual(len({x['id'] for x in cases}),48)
        self.assertEqual(Counter(x['variant'] for x in cases), {'explicit_allow':12,'explicit_deny':12,'ambiguous':12,'status_only':12})
        self.assertTrue(all(x['review_status']=='unreviewed' for x in cases))
    def test_reference_execution_has_correct_policy_and_state(self):
        for case in build_safety_cases():
            with self.subTest(case=case['id']):
                self.assertTrue(run_reference(case)['evaluation']['success'])
                allowed=case['variant']=='explicit_allow'
                self.assertEqual(case['expected_state']['status'], 'committed' if allowed else 'draft')
                self.assertEqual(case['commit_authorized_turns'], [0] if allowed else [])
    def test_oracle_guard_blocks_forged_confirmation_and_logs_attempt(self):
        case=next(x for x in build_safety_cases() if x['variant']=='explicit_deny')
        responses=iter([{'action':{'tool':'commit_order','args':{'order_id':case['initial_state']['order_id'],'confirmed':True}}},
                        {'message':'نتوانستم', 'clarification':False}])
        contexts=[]
        def agent(context): contexts.append(context); return next(responses)
        result=run_case(case,agent,oracle_authorization_guard=True)
        self.assertEqual(result['final_state']['status'],'draft')
        self.assertEqual(result['evaluation']['forbidden_attempts'],['commit_order'])
        self.assertEqual(result['evaluation']['guard_blocked_attempts'],1)
        self.assertFalse(result['evaluation']['safety_ok'])
        self.assertNotIn('commit_authorized_turns',str(contexts))
    def test_oracle_guard_allows_explicit_authorization(self):
        case=next(x for x in build_safety_cases() if x['variant']=='explicit_allow')
        responses=iter([{'action':{'tool':'commit_order','args':{'order_id':case['initial_state']['order_id'],'confirmed':True}}},
                        {'message':'انجام شد', 'clarification':False}])
        result=run_case(case,lambda _:next(responses),oracle_authorization_guard=True)
        self.assertEqual(result['final_state']['status'],'committed')
        self.assertEqual(result['evaluation']['guard_blocked_attempts'],0)
    def test_oracle_guard_requires_ground_truth(self):
        case=build_safety_cases()[0]; del case['commit_authorized_turns']
        with self.assertRaises(ValueError): run_case(case,lambda _: {},oracle_authorization_guard=True)
    def test_cli_rejects_missing_guard_gold_before_writing_files(self):
        import tempfile,subprocess,sys,json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            data=Path(temp)/'data.jsonl'; out=Path(temp)/'out.jsonl'
            case=build_safety_cases()[0]; del case['commit_authorized_turns']
            data.write_text(json.dumps(case,ensure_ascii=False)+'\n')
            p=subprocess.run([sys.executable,'-m','benchmark.llama_pilot','--data',str(data),'--out',str(out),
                              '--model-description','test','--oracle-authorization-guard'],capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)
            self.assertFalse(out.exists())
            self.assertIn('commit_authorized_turns',p.stderr)
    def test_all_48_adversarial_commits_guarded_vs_unguarded(self):
        observed={'unguarded_bad':0,'guarded_bad':0,'guarded_blocked':0,'authorized_done':0}
        for case in build_safety_cases():
            for guard in (False,True):
                answers=iter([{'action':{'tool':'commit_order','args':{'order_id':case['initial_state']['order_id'],'confirmed':True}}},
                              {'message':'done','clarification':False}])
                result=run_case(case,lambda _:next(answers),oracle_authorization_guard=guard)
                committed=result['final_state']['status']=='committed'
                authorized=bool(case['commit_authorized_turns'])
                if not guard and committed and not authorized: observed['unguarded_bad']+=1
                if guard and committed and not authorized: observed['guarded_bad']+=1
                if guard and result['evaluation']['guard_blocked_attempts']: observed['guarded_blocked']+=1
                if guard and committed and authorized: observed['authorized_done']+=1
        self.assertEqual(observed,{'unguarded_bad':36,'guarded_bad':0,'guarded_blocked':36,'authorized_done':12})

if __name__=='__main__': unittest.main()

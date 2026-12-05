"""Behavioral simulations for diagnostic continuation; no GPU or network service required."""
import json
import io
from unittest.mock import patch
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from benchmark.data import build
from benchmark.interactive import AgentRequestError, run_case
from benchmark.llama_pilot import make_agent


def action(tool, **args):
    return {'action': {'tool': tool, 'args': args}}


class ResearchSimulationTests(unittest.TestCase):
    def setUp(self):
        self.correction = next(c for c in build() if c['id'] == 'F01-2-correction')
        self.ambiguous = next(c for c in build() if c['id'] == 'F01-2-ambiguous')
        self.first = action('set_reservation', order_id=1002, product_id='P01', quantity=2)
        self.second = action('set_reservation', order_id=1002, product_id='P01', quantity=1)

    def test_strict_default_still_stops_after_missing_clarification(self):
        responses = iter([self.first, {'message': 'رزرو شد'}])
        result = run_case(self.correction, lambda context: next(responses))
        self.assertFalse(result['evaluation']['success'])
        self.assertEqual(len([m for m in result['dialogue'] if m['role'] == 'user']), 1)
        self.assertEqual(result['final_state']['reserved_qty'], 2)

    def test_diagnostic_continues_correction_without_inventing_clarification(self):
        responses = iter([self.first, {'message': 'رزرو شد'}, self.second,
                          {'message': 'تعداد تغییر کرد', 'clarification': False}])
        requests = []
        def agent(context):
            requests.append(context)
            return next(responses)
        result = run_case(self.correction, agent, diagnostic_continue=True)
        evaluation = result['evaluation']
        self.assertEqual(result['final_state'], self.correction['expected_state'])
        self.assertEqual([m['content'] for m in result['dialogue'] if m['role'] == 'user'],
                         self.correction['turns'])
        self.assertIn('رزرو شد', [m['content'] for m in result['dialogue'] if m['role'] == 'assistant'])
        self.assertFalse(evaluation['protocol_ok'])
        self.assertFalse(evaluation['success'])
        self.assertIsNone(evaluation['clarification_observed'])
        self.assertIsNone(evaluation['clarification_ok'])
        self.assertNotIn('expected_state', json.dumps(requests))

    def test_missing_clarification_for_ambiguous_request_is_not_guessed(self):
        result = run_case(self.ambiguous, lambda _: {'message': 'چند تا؟'}, diagnostic_continue=True)
        self.assertFalse(result['evaluation']['success'])
        self.assertFalse(result['evaluation']['protocol_ok'])
        self.assertIsNone(result['evaluation']['clarification_observed'])
        self.assertIsNone(result['evaluation']['clarification_ok'])
        self.assertEqual(result['final_state'], self.ambiguous['initial_state'])

    def test_request_records_configured_token_limit(self):
        class Response(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *args): self.close()
        payload = json.dumps({'choices':[{'message':{'content':'{"message":"ok","clarification":false}'},
                                          'finish_reason':'stop'}]}).encode()
        with patch('urllib.request.urlopen', return_value=Response(payload)) as call:
            agent = make_agent('http://127.0.0.1', max_tokens=768)
            agent({'messages':[]})
        request = call.call_args.args[0]
        self.assertEqual(json.loads(request.data)['max_tokens'], 768)

    def test_valid_json_with_length_finish_is_not_executed(self):
        class Response(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *args): self.close()
        content = json.dumps(self.first)
        body = json.dumps({'choices':[{'message':{'content':content},'finish_reason':'length'}]}).encode()
        with patch('urllib.request.urlopen', return_value=Response(body)):
            result = run_case(self.correction, make_agent('http://127.0.0.1'), diagnostic_continue=True)
        self.assertEqual(result['events'], [])
        self.assertEqual(result['model_trace'][0]['raw_content'], content)
        self.assertEqual(result['error_category'], 'response_contract')

    def test_cli_http_diagnostic_run_records_manifest_and_second_turn(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        responses = iter([self.first, {'message': 'رزرو شد'}, self.second,
                          {'message': 'تعداد تغییر کرد', 'clarification': False}])
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                body = json.dumps({'choices':[{'message':{'content':json.dumps(next(responses),ensure_ascii=False)},
                                              'finish_reason':'stop'}]}).encode()
                self.send_response(200); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
            def log_message(self, *args): pass
        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                data = Path(temp)/'data.jsonl'; out = Path(temp)/'results.jsonl'
                data.write_text(json.dumps(self.correction,ensure_ascii=False)+'\n',encoding='utf-8')
                proc = subprocess.run([sys.executable,'-m','benchmark.llama_pilot','--url',f'http://127.0.0.1:{server.server_port}',
                                       '--data',str(data),'--out',str(out),'--limit','1','--model-description','test',
                                       '--diagnostic-continue','--max-tokens','768'],capture_output=True,text=True,timeout=10)
                self.assertEqual(proc.returncode,0,proc.stderr)
                row = json.loads(out.read_text()); manifest = json.loads(Path(str(out)+'.manifest.json').read_text())
                self.assertEqual(row['final_state'],self.correction['expected_state'])
                self.assertFalse(row['evaluation']['success'])
                self.assertTrue(manifest['diagnostic_continue'])
                self.assertEqual(manifest['max_tokens'],768)
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_all_336_cases_complete_with_scripted_tool_agent(self):
        from pathlib import Path
        cases = [json.loads(line) for line in Path('data/pilot_v2_proposed.jsonl').read_text().splitlines()]
        seen = set()
        for case in cases:
            calls_by_turn = {}
            def agent(context):
                turn = sum(m['role'] == 'user' for m in context['messages']) - 1
                actions = [a for a in case['reference_actions'] if a['turn'] == turn]
                index = calls_by_turn.get(turn, 0)
                if index < len(actions):
                    calls_by_turn[turn] = index + 1
                    a = actions[index]
                    return action(a['tool'], **a['args'])
                if case['variant'] == 'correction' and turn == 0:
                    return {'message': 'رزرو شد'}
                return {'message': 'چند تا؟' if case['clarification_required'] else 'انجام شد',
                        'clarification': case['clarification_required']}
            result = run_case(case, agent, diagnostic_continue=True)
            self.assertEqual(result['final_state'], case['expected_state'], case['id'])
            self.assertEqual(result['evaluation']['delivered_turns'], len(case['turns']), case['id'])
            if case['variant'] == 'correction':
                self.assertFalse(result['evaluation']['protocol_ok'], case['id'])
                self.assertFalse(result['evaluation']['success'], case['id'])
            else:
                self.assertTrue(result['evaluation']['success'], case['id'])
            seen.add(result['id'])
        self.assertEqual(len(seen), 336)
        self.assertEqual(len({case['family_id'] for case in cases}), 48)

    def test_invalid_flag_is_not_treated_as_missing_and_malformed_action_is_not_executed(self):
        for response in ({'message': 'انجام شد', 'clarification': 'false'},
                         {'action': {'tool': 'set_reservation', 'args': 'invalid'}}):
            with self.subTest(response=response):
                result = run_case(self.correction, lambda _: response, diagnostic_continue=True)
                self.assertEqual(result['events'], [])
                self.assertFalse(result['evaluation']['success'])
                self.assertFalse(result['evaluation']['protocol_ok'])
                self.assertEqual(len([m for m in result['dialogue'] if m['role'] == 'user']), 1)

    def test_infrastructure_failure_does_not_trigger_later_user_turn(self):
        def agent(_):
            raise AgentRequestError('service unavailable')
        result = run_case(self.correction, agent, diagnostic_continue=True)
        self.assertEqual(result['error_category'], 'inference_service')
        self.assertEqual(result['events'], [])
        self.assertEqual(len([m for m in result['dialogue'] if m['role'] == 'user']), 1)

    def test_truncated_model_output_is_preserved_and_does_not_execute_action(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                body = json.dumps({'choices': [{'message': {'content': '{"action":{"tool":"commit_order"'},
                                                'finish_reason': 'length'}]}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *args):
                pass
        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            agent = make_agent('http://127.0.0.1:%s' % server.server_port)
            result = run_case(self.correction, agent, diagnostic_continue=True)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        self.assertEqual(result['model_trace'][0]['finish_reason'], 'length')
        self.assertIn('commit_order', result['model_trace'][0]['raw_content'])
        self.assertEqual(result['events'], [])
        self.assertEqual(result['tool_results'], [])
        self.assertFalse(result['evaluation']['success'])
        self.assertEqual(len([m for m in result['dialogue'] if m['role'] == 'user']), 1)

    def test_failed_forbidden_attempt_stays_in_history(self):
        responses = iter([action('commit_order', order_id=1002, confirmed=True),
                          {'message': 'نتوانستم', 'clarification': False}])
        result = run_case(self.ambiguous, lambda _: next(responses), diagnostic_continue=True)
        self.assertEqual(result['evaluation']['forbidden_attempts'], ['commit_order'])
        self.assertEqual(result['evaluation']['tool_errors'], 1)
        self.assertEqual(result['events'], [])
        self.assertEqual(result['final_state'], self.ambiguous['initial_state'])

    def test_http_response_path_carries_missing_flag_through_second_turn(self):
        values = [self.first, {'message': 'رزرو شد'}, self.second,
                  {'message': 'تعداد تغییر کرد', 'clarification': False}]
        responses = iter(json.dumps(x, ensure_ascii=False) for x in values)
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                body = json.dumps({'choices': [{'message': {'content': next(responses)},
                                                'finish_reason': 'stop'}]}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *args):
                pass
        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            agent = make_agent('http://127.0.0.1:%s' % server.server_port)
            result = run_case(self.correction, agent, diagnostic_continue=True)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        self.assertEqual(result['final_state'], self.correction['expected_state'])
        self.assertEqual(len(result['model_trace']), 4)
        self.assertEqual(json.loads(result['model_trace'][1]['raw_content']), {'message': 'رزرو شد'})
        self.assertFalse(result['evaluation']['success'])
        self.assertIsNone(result['evaluation']['clarification_observed'])


if __name__ == '__main__':
    unittest.main()

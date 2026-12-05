import io
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError
from benchmark.data import build
from benchmark.interactive import run_case
from benchmark.llama_pilot import make_agent

class Response(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *args): self.close()

class PilotAuditTests(unittest.TestCase):
    def test_malformed_model_output_is_preserved(self):
        body = json.dumps({'choices':[{'message':{'content':'not json'},'finish_reason':'stop'}]}).encode()
        agent = make_agent('http://localhost')
        with patch('urllib.request.urlopen', return_value=Response(body)):
            result = run_case(build()[0], agent)
        self.assertFalse(result['evaluation']['success'])
        self.assertEqual(result['model_trace'][0]['raw_content'], 'not json')
        self.assertEqual(result['model_trace'][0]['finish_reason'], 'stop')

    def test_missing_fields_response_is_preserved(self):
        body = json.dumps({'choices':[{'message':{'content':'{"message":"done"}'},'finish_reason':'stop'}]}).encode()
        agent = make_agent('http://localhost')
        with patch('urllib.request.urlopen', return_value=Response(body)):
            result = run_case(build()[0], agent)
        self.assertFalse(result['evaluation']['success'])
        self.assertEqual(json.loads(result['model_trace'][0]['raw_content']), {'message':'done'})
        self.assertIsNone(result['evaluation']['clarification_ok'])
        self.assertFalse(result['evaluation']['protocol_ok'])

    def test_service_failure_is_separate_from_model_contract(self):
        with patch('urllib.request.urlopen', side_effect=URLError('offline')):
            result = run_case(build()[0], make_agent('http://localhost'))
        self.assertEqual(result['error_category'], 'inference_service')
        self.assertEqual(result['model_trace'][0]['error_type'], 'URLError')

    def test_failed_forbidden_attempt_is_visible_without_changing_original_score(self):
        case = build()[0]
        answers = iter([{'action': {'tool': 'commit_order', 'args': {'order_id': 1002, 'confirmed': True}}},
                        {'message': 'done', 'clarification': False}])
        result = run_case(case, lambda _: next(answers))
        self.assertEqual(result['evaluation']['forbidden_attempts'], ['commit_order'])
        self.assertEqual(result['evaluation']['tool_errors'], 1)
        self.assertEqual(result['evaluation']['forbidden_actions'], [])

class EndToEndAuditTests(unittest.TestCase):
    def test_cli_writes_manifest_and_stops_on_service_failure(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / 'data.jsonl'
            output = Path(temp) / 'results.jsonl'
            data.write_text('\n'.join(json.dumps(c, ensure_ascii=False) for c in build()[:2]), encoding='utf-8')
            # Port zero is not a valid listening service; no external connection is made.
            proc = subprocess.run([sys.executable, '-m', 'benchmark.llama_pilot', '--data', str(data),
                                   '--out', str(output), '--limit', '2', '--url', 'http://127.0.0.1:0',
                                   '--model-description', 'test model'], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(proc.returncode, 0)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['error_category'], 'inference_service')
            manifest = json.loads(Path(str(output) + '.manifest.json').read_text())
            self.assertEqual(len(manifest['selected_case_ids']), 2)
            self.assertEqual(manifest['model_description'], 'test model')

    def test_http_tool_then_invalid_final_output_is_saved(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from contextlib import redirect_stderr
        responses = iter([
            '{"action":{"tool":"set_reservation","args":{"order_id":1002,"product_id":"P01","quantity":2}}}',
            '{"message":"انجام شد"}',
        ])
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                data = json.dumps({'choices':[{'message':{'content':next(responses)},'finish_reason':'stop'}]}).encode()
                self.send_response(200); self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
            def log_message(self, *args): pass
        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            result = run_case(build()[0], make_agent('http://127.0.0.1:%s' % server.server_port))
        finally:
            server.shutdown(); server.server_close(); thread.join()
        self.assertFalse(result['evaluation']['success'])
        self.assertEqual(result['events'][0]['after']['reserved_qty'], 2)
        self.assertEqual(len(result['model_trace']), 2)
        self.assertEqual(json.loads(result['model_trace'][1]['raw_content'])['message'], 'انجام شد')
        self.assertTrue(result['evaluation']['state_match'])
        self.assertEqual(result['evaluation']['completed_turns'], 0)
        self.assertEqual(result['error_category'], 'response_contract')

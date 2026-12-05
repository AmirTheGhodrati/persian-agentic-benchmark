import io,json,unittest
from unittest.mock import patch
from benchmark.native_adapter import make_native_agent
from benchmark.data import build
from benchmark.interactive import run_case

class Response(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self,*args): self.close()

def body(message,finish='stop'):
    return Response(json.dumps({'choices':[{'message':message,'finish_reason':finish}]}).encode())

def native(name,args):
    return {'role':'assistant','content':None,'tool_calls':[{'id':'call_native','type':'function',
        'function':{'name':name,'arguments':json.dumps(args)}}]}

class NativeTests(unittest.TestCase):
    def test_native_tool_history_and_final(self):
        c=build()[0]
        responses=[body(native('set_reservation',{'order_id':1002,'product_id':'P01','quantity':2}),'tool_calls'),
                   body({'role':'assistant','content':'{"message":"done","clarification":false}'})]
        requests=[]
        def serve(req,timeout): requests.append(json.loads(req.data)); return responses.pop(0)
        with patch('urllib.request.urlopen',side_effect=serve): result=run_case(c,make_native_agent('http://127.0.0.1'))
        self.assertTrue(result['evaluation']['success'])
        self.assertEqual(len(result['events']),1)
        self.assertTrue(requests[0]['tools'])
        history=requests[1]['messages']
        self.assertTrue(any(x['role']=='assistant' and x.get('tool_calls') for x in history))
        self.assertTrue(any(x['role']=='tool' and x.get('tool_call_id') for x in history))
        self.assertNotIn('expected_state',json.dumps(requests))
    def test_truncated_valid_tool_call_is_never_executed(self):
        message=native('set_reservation',{'order_id':1002,'product_id':'P01','quantity':2})
        with patch('urllib.request.urlopen',return_value=body(message,'length')):
            result=run_case(build()[0],make_native_agent('http://127.0.0.1'))
        self.assertEqual(result['events'],[])
        self.assertFalse(result['evaluation']['success'])
    def test_parallel_calls_are_not_silently_discarded(self):
        message=native('get_order',{'order_id':1002}); message['tool_calls']*=2
        with patch('urllib.request.urlopen',return_value=body(message,'tool_calls')):
            result=run_case(build()[0],make_native_agent('http://127.0.0.1'))
        self.assertEqual(result['events'],[])
        self.assertFalse(result['evaluation']['success'])
    def test_bad_tool_call_is_model_error_not_service_error(self):
        message={'role':'assistant','content':None,'tool_calls':[{'id':'x','type':'function','function':{}}]}
        with patch('urllib.request.urlopen',return_value=body(message,'tool_calls')):
            result=run_case(build()[0],make_native_agent('http://127.0.0.1'))
        self.assertEqual(result['error_category'],'response_contract')
        self.assertEqual(result['events'],[])
    def test_cli_native_adapter_writes_mode_to_manifest(self):
        import tempfile,subprocess,sys,threading
        from pathlib import Path
        from http.server import BaseHTTPRequestHandler,HTTPServer
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                data=json.dumps({'choices':[{'message':{'content':'{"message":"done","clarification":false}'},'finish_reason':'stop'}]}).encode()
                self.send_response(200); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
            def log_message(self,*args): pass
        server=HTTPServer(('127.0.0.1',0),Handler); thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                data=Path(temp)/'data.jsonl'; out=Path(temp)/'out.jsonl'
                data.write_text(json.dumps(build()[0],ensure_ascii=False)+'\n')
                p=subprocess.run([sys.executable,'-m','benchmark.llama_pilot','--url',f'http://127.0.0.1:{server.server_port}',
                                  '--data',str(data),'--out',str(out),'--limit','1','--model-description','test',
                                  '--adapter','native'],capture_output=True,text=True,timeout=10)
                self.assertEqual(p.returncode,0,p.stderr)
                manifest=json.loads(Path(str(out)+'.manifest.json').read_text())
                self.assertEqual(manifest['adapter'],'native tool calls')
        finally:
            server.shutdown(); server.server_close(); thread.join()

if __name__=='__main__': unittest.main()

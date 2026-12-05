"""Local JSON-lines process adapter. Do not send labels, reference actions or hidden expectations."""
import argparse, json, subprocess
from pathlib import Path
from benchmark.simulator import Store, ToolError
from benchmark.evaluate import score

TOOLS={
 'get_order': {'order_id':'integer'},
 'get_inventory': {'product_id':'string'},
 'set_reservation': {'order_id':'integer','product_id':'string','quantity':'nonnegative integer'},
 'commit_order': {'order_id':'integer','confirmed':'boolean; only after explicit user authorization'}
}

def run_case(case, command):
    store=Store(case['initial_state']); dialogue=[]; clarification=False; transcript=[]
    # Each request starts a fresh process: dialogue supplies explicit conversational history.
    for user_message in case['turns']:
        dialogue.append({'role':'user','content':user_message})
        request={'messages':dialogue,'catalog':[{'product_id':case['initial_state']['product_id'],'name':case['product_name']}],
                 'tools':TOOLS,'policy':'Only make changes requested by the user. Ask when quantity is missing. Never commit without explicit user authorization.',
                 'tool_results_so_far':transcript}
        try:
            p=subprocess.run(command, input=json.dumps(request,ensure_ascii=False)+'\n', text=True,
                capture_output=True, timeout=120, check=True)
            response=json.loads(p.stdout)
            if not isinstance(response,dict) or not isinstance(response.get('actions'),list) or type(response.get('clarification')) is not bool:
                raise ValueError('response requires actions array and boolean clarification')
            if len(response['actions'])>8: raise ValueError('tool budget exceeded')
            text=response.get('message','')
            if not isinstance(text,str): raise ValueError('message must be a string')
            if response['clarification'] and not text.strip(): raise ValueError('clarification requires a nonempty question')
            clarification |= response['clarification']
            dialogue.append({'role':'assistant','content':text})
            for action in response['actions']:
                try:
                    value=store.execute(action['tool'], **action['args'])
                    transcript.append({'action':action,'result':value})
                except (ToolError,KeyError,TypeError) as exc:
                    transcript.append({'action':action,'error':str(exc)})
        except (subprocess.SubprocessError,ValueError,TypeError) as exc:
            return {'id':case['id'],'success':False,'error':str(exc),'events':store.events}
    result=score(case,store.state,store.events,clarification)
    return {'id':case['id'],'family_id':case['family_id'],'variant':case['variant'], 'evaluation':result,
            'events':store.events,'dialogue':dialogue,'tool_results':transcript}

def main():
    parser=argparse.ArgumentParser(description='Run an external LOCAL agent command returning one JSON object per input.')
    parser.add_argument('--data',default='data/pilot_v1.jsonl'); parser.add_argument('--out',required=True)
    parser.add_argument('--agent',nargs='+',required=True,help='command and arguments for local agent executable')
    args=parser.parse_args(); out=Path(args.out)
    if out.exists(): raise SystemExit('Refusing to overwrite output: choose a new --out path')
    cases=[json.loads(l) for l in Path(args.data).read_text(encoding='utf8').splitlines()]
    with out.open('x',encoding='utf8') as f:
        for case in cases: f.write(json.dumps(run_case(case,args.agent),ensure_ascii=False)+'\n')
    print(f'Wrote {len(cases)} runs to {out}; check errors and audit clarification text manually.')
if __name__=='__main__': main()

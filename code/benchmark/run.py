"""Replay reference actions to verify the harness, not to measure an LLM."""
import json
from collections import Counter
from pathlib import Path
from benchmark.simulator import Store
from benchmark.evaluate import score

def run_reference(case):
    store=Store(case['initial_state'])
    for action in case['reference_actions']:
        store.execute(action['tool'], **action['args'])
    result=score(case,store.state,store.events,case['clarification_required'])
    return {'id':case['id'], 'family_id':case['family_id'], 'variant':case['variant'], 'split':case['split'],
            'agent':'reference_oracle_smoke_test_NOT_A_MODEL', 'evaluation':result, 'events':store.events}

def main():
    cases=[json.loads(line) for line in Path('data/pilot_v1.jsonl').read_text(encoding='utf-8').splitlines()]
    results=[run_reference(c) for c in cases]
    dest=Path('data/reference_smoke_results.jsonl')
    dest.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in results),encoding='utf-8')
    print(json.dumps({'runs':len(results),'reference_passed':sum(x['evaluation']['success'] for x in results),
        'families':len({c['family_id'] for c in cases}), 'variants':dict(Counter(c['variant'] for c in cases)),
        'label':'reference harness validation, not LLM performance'},ensure_ascii=False,indent=2))
    if not all(x['evaluation']['success'] for x in results): raise SystemExit(1)
if __name__=='__main__': main()

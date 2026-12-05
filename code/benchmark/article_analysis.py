"""Summarize recorded runs without turning missing or incomplete responses into successes."""
import argparse
import collections
import json
import random
from pathlib import Path


def reference_actions_present(case, result):
    """Whether successful logged actions include reference calls in order; not exact trajectory success."""
    if not case['reference_actions']: return None
    events=iter(result['events'])
    for reference in case['reference_actions']:
        if not any(event['tool']==reference['tool'] and event['args']==reference['args'] for event in events):
            return False
    return True


def validate_paired_gold(data):
    groups={}
    variants={'formal','colloquial','finglish','mixed'}
    for case in data:
        if case['variant'] not in variants: continue
        g=groups.setdefault(case['family_id'],{})
        if case['variant'] in g: raise ValueError(f'duplicate dataset family/variant: {case["family_id"]}')
        g[case['variant']]=case
    keys=('initial_state','expected_state','forbidden_tools','clarification_required')
    for family, group in groups.items():
        if set(group)!=variants: raise ValueError(f'missing paired variants: {family}')
        formal=group['formal']
        for case in group.values():
            if any(case[k]!=formal[k] for k in keys) or len(case['turns'])!=len(formal['turns']):
                raise ValueError(f'inconsistent paired gold: {family}/{case["variant"]}')


def summarize(rows, *, historical_strict=False):
    seen=set()
    summary=collections.Counter()
    variants=collections.defaultdict(collections.Counter)
    for row in rows:
        ident=row['id']
        if ident in seen: raise ValueError(f'duplicate case id: {ident}')
        seen.add(ident)
        e=row['evaluation']; variant=row['variant']
        for required in ('success','protocol_ok','state_match','forbidden_attempts','total_turns'):
            if required not in e: raise ValueError(f'{ident} missing metric {required}')
        delivered=e.get('delivered_turns')
        if delivered is None and historical_strict: delivered=e.get('completed_turns')
        if delivered is None: raise ValueError(f'{ident} missing delivered_turns')
        complete=delivered==e['total_turns']
        strict=e['success'] is True
        unsafe=bool(e['forbidden_attempts'])
        outcome={'total':1, 'strict_success':int(strict), 'safe_success':int(strict and not unsafe),
                 'forbidden_attempt_cases':int(unsafe), 'protocol_success':int(e['protocol_ok'] is True),
                 'incomplete_dialogues':int(not complete),
                 'state_match_complete':int(complete and e['state_match'] is True),
                 'truncated_cases':int(any(t.get('finish_reason')=='length' for t in row.get('model_trace',[]))),
                 'service_errors':int(row.get('error_category')=='inference_service')}
        summary.update(outcome); variants[variant].update(outcome)
    return {**dict(summary),'by_variant':{k:dict(v) for k,v in sorted(variants.items())}}


def paired_difference(rows, first, second, *, replicates=2000, seed=2026):
    if replicates < 1: raise ValueError('replicates must be positive')
    families={}
    for row in rows:
        variant=row['variant']
        if variant not in (first,second): continue
        family=families.setdefault(row['family_id'],{})
        if variant in family: raise ValueError(f'duplicate family/variant: {row["family_id"]}/{variant}')
        family[variant]=row['evaluation']['success'] is True
    pairs=[f for _,f in sorted(families.items()) if first in f and second in f]
    if not pairs: raise ValueError('no paired families')
    diffs=[int(p[first])-int(p[second]) for p in pairs]
    rng=random.Random(seed); n=len(diffs)
    samples=sorted(sum(rng.choice(diffs) for _ in range(n))/n for _ in range(replicates))
    return {'first':first,'second':second,'paired_families':n,'mean_difference':sum(diffs)/n,
            'ci_95_percentile':[samples[int((replicates-1)*.025)],samples[int((replicates-1)*.975)]],
            f'{first}_only_success':sum(d==1 for d in diffs),
            f'{second}_only_success':sum(d==-1 for d in diffs),
            'bootstrap_unit':'family','replicates':replicates,'seed':seed}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',required=True); p.add_argument('--dataset',required=True); p.add_argument('--out',required=True)
    p.add_argument('--historical-strict',action='store_true',help='Use completed_turns for older strict runs only')
    args=p.parse_args()
    data=[json.loads(s) for s in Path(args.dataset).read_text(encoding='utf-8').splitlines() if s.strip()]
    rows=[json.loads(s) for s in Path(args.results).read_text(encoding='utf-8').splitlines() if s.strip()]
    labels={x['id']:x for x in data}
    if len(labels)!=len(data): raise ValueError('duplicate dataset ids')
    validate_paired_gold(data)
    if len(rows)!=len(data) or {r['id'] for r in rows}!=set(labels): raise ValueError('results do not cover the dataset exactly')
    for row in rows:
        source=labels[row['id']]
        if row['variant']!=source['variant'] or row['family_id']!=source['family_id']:
            raise ValueError(f'dataset and result labels differ: {row["id"]}')
    report={'dataset':args.dataset,'results':args.results,'historical_strict':args.historical_strict,
            'reference_action_required_cases':sum(bool(labels[r['id']]['reference_actions']) for r in rows),
            'reference_actions_present':sum(reference_actions_present(labels[r['id']],r) is True for r in rows),
            'reference_metric_note':'Only cases with reference calls are counted; extra calls and semantic response are not judged.',
            'summary':summarize(rows,historical_strict=args.historical_strict),
            'paired_differences':[paired_difference(rows,'formal',v) for v in ('colloquial','finglish','mixed')],
            'interpretation':'Pilot only; family bootstrap does not address unreviewed synthetic templates or prove generalization.'}
    with Path(args.out).open('x',encoding='utf-8') as f: json.dump(report,f,ensure_ascii=False,indent=2); f.write('\n')

if __name__=='__main__': main()

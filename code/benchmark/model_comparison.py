"""Paired, family-clustered descriptive comparisons; never merge distinct runs."""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path


def compare_models(first,second,*,replicates=2000,seed=2026):
    if replicates < 1: raise ValueError('replicates must be positive')
    a={r['id']:r for r in first}; b={r['id']:r for r in second}
    if len(a)!=len(first) or len(b)!=len(second): raise ValueError('duplicate case ids')
    if not a or set(a)!=set(b): raise ValueError('unmatched case ids')
    groups=collections.defaultdict(list)
    for ident in sorted(a):
        x,y=a[ident],b[ident]
        if (x['family_id'],x['variant'])!=(y['family_id'],y['variant']): raise ValueError('case labels differ')
        groups['all'].append((x['family_id'],x['evaluation']['success'] is True,y['evaluation']['success'] is True))
        groups[x['variant']].append((x['family_id'],x['evaluation']['success'] is True,y['evaluation']['success'] is True))
    result={}
    for label,values in sorted(groups.items()):
        clusters=collections.defaultdict(list)
        for family,x,y in values: clusters[family].append(int(x)-int(y))
        families=sorted(clusters); rng=random.Random(seed); n=len(families)
        samples=[]
        for _ in range(replicates):
            selected=[rng.choice(families) for _ in range(n)]
            samples.append(sum(sum(clusters[f]) for f in selected)/sum(len(clusters[f]) for f in selected))
        samples.sort()
        result[label]={'paired_cases':len(values),'paired_families':n,
                       'first_success':sum(x for _,x,_ in values),'second_success':sum(y for _,_,y in values),
                       'first_only_success':sum(x and not y for _,x,y in values),
                       'second_only_success':sum(y and not x for _,x,y in values),
                       'difference':sum(int(x)-int(y) for _,x,y in values)/len(values),
                       'ci_95_percentile':[samples[int((replicates-1)*.025)],samples[int((replicates-1)*.975)]],
                       'bootstrap_unit':'family','replicates':replicates,'seed':seed}
    return result


def main():
    parser=argparse.ArgumentParser()
    for x in ('first','second','dataset','out'):parser.add_argument('--'+x,required=True)
    args=parser.parse_args()
    def read(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]
    a,b,data=read(args.first),read(args.second),read(args.dataset)
    manifests=[json.loads(Path(p+'.manifest.json').read_text(encoding='utf-8')) for p in (args.first,args.second)]
    keys=('dataset_sha256','selected_case_ids','code_sha256','temperature','max_tokens','max_tool_calls_per_turn','diagnostic_continue','adapter','runtime_config')
    for k in keys:
        if k not in manifests[0] or manifests[0][k]!=manifests[1].get(k):raise ValueError(f'run settings mismatch: {k}')
    digest=hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest()
    if digest!=manifests[0]['dataset_sha256']:raise ValueError('dataset hash mismatch')
    if len(data)!=len({x['id'] for x in data}) or {x['id'] for x in data}!={x['id'] for x in a}:raise ValueError('dataset coverage mismatch')
    labels={x['id']:(x['family_id'],x['variant']) for x in data}
    for row in a+b:
        if labels.get(row['id'])!=(row['family_id'],row['variant']):raise ValueError('dataset labels differ')
    results=compare_models(a,b)
    report={'first_model':manifests[0]['model_description'],'second_model':manifests[1]['model_description'],
            'dataset_sha256':digest,'comparison':results,
            'limitations':'Exploratory synthetic unreviewed templates; family bootstrap does not establish population generalization.'}
    with Path(args.out).open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2); f.write('\n')

if __name__=='__main__':main()

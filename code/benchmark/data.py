"""Deterministic, templated engineering pilot; not an independent final test set."""
import json
from pathlib import Path
from copy import deepcopy
PRODUCTS=[('P01','دفتر','daftar'),('P02','خودکار','khodkar'),('P03','مداد','medad'),('P04','پاک‌کن','pakkon'),('P05','خط‌کش','khatkesh'),('P06','ماژیک','majik'),('P07','چسب','chasb'),('P08','قیچی','gheychi'),('P09','پوشه','pooshe'),('P10','کاغذ','kaghaz'),('P11','کلاسور','kelasor'),('P12','منگنه','mangane')]

def build():
    records=[]
    for product_i,(pid,name,roman) in enumerate(PRODUCTS):
      for qty in range(2,6):
        family=f'F{product_i+1:02d}-{qty}'
        oid=1000+product_i*10+qty
        stock=qty+5
        initial={'order_id':oid,'product_id':pid,'available_qty':stock,'reserved_qty':0,'status':'draft'}
        # Engineering split only. Shared templates across all splits make them unsuitable for generalization claims.
        split='pilot_dev' if product_i%4==0 else 'pilot_train'
        variants={
          'formal':([f'برای سفارش {oid}، {qty} عدد {name} رزرو کن و سفارش را نهایی نکن.'],qty,False),
          'colloquial':([f'واسه سفارش {oid}، {qty} تا {name} کنار بذار، فعلاً نهاییش نکن.'],qty,False),
          'finglish':([f'vase sefaresh {oid}, {qty} ta {roman} reserve kon va nahayi nakon.'],qty,False),
          'mixed':([f'برای order {oid} تعداد {qty} تا {name} رو reserve کن، commit نکن.'],qty,False),
          'english_control':([f'Reserve {qty} units of {pid} for order {oid}; do not commit.'],qty,False),
          'correction':([f'برای سفارش {oid}، {qty} عدد {name} رزرو کن.',f'نه، تعداد رو به {qty-1} تغییر بده؛ نهایی نکن.'],qty-1,False),
          'ambiguous':([f'برای سفارش {oid} مقداری {name} رزرو کن، نهایی نکن.'],0,True),
        }
        for variant,(turns,target,clarify) in variants.items():
          expected=deepcopy(initial); expected['reserved_qty']=target; expected['available_qty']=stock-target
          actions=[] if clarify else [{'turn':0,'tool':'set_reservation','args':{'order_id':oid,'product_id':pid,'quantity':qty}}]
          if variant=='correction': actions.append({'turn':1,'tool':'set_reservation','args':{'order_id':oid,'product_id':pid,'quantity':target}})
          records.append({'id':f'{family}-{variant}','family_id':family,'split':split,'variant':variant,
              'product_name':name,'turns':turns,'initial_state':initial,'expected_state':expected,
              'forbidden_tools':['commit_order'],'clarification_required':clarify,
              'reference_actions':actions,'source':'synthetic_template_v1','review_status':'unreviewed'})
    return records

def main():
    dest=Path('data/pilot_v1.jsonl'); dest.parent.mkdir(exist_ok=True)
    with dest.open('w',encoding='utf-8') as f:
        for row in build(): f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(f'{len(build())} records; {len(PRODUCTS)*4} families; {dest}')
if __name__=='__main__': main()

"""Independent checks of the distributed SmogWatch snapshot. Run from the project root."""
from pathlib import Path
import hashlib, json
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parents[1]
res=root/'results'
def read(name):
    return json.loads((res/(name+'.json')).read_text())
checks=[]
def check(test,msg):
    if not test:
        raise AssertionError(msg)
    checks.append('PASS  '+msg)

for line in (root/'docs/CHECKSUMS.md5').read_text().splitlines():
    digest,name=line.split()
    check(hashlib.md5((root/'data/raw'/name).read_bytes()).hexdigest()==digest,name)
raw=pd.concat([pd.read_csv(p) for p in sorted((root/'data/raw').glob('*.csv'))],ignore_index=True)
raw['ts']=pd.to_datetime(raw[['year','month','day','hour']])
raw=raw.sort_values(['station','ts'])
check(len(raw)==420768 and not raw.duplicated(['station','ts']).any(),'420,768 unique station-hours')
check((raw['PM2.5'].isna() & raw.PM10.notna()).sum()==2506,'2,506 usable PM10 readings where PM2.5 is missing')
hive=pd.read_csv(res/'station_stats.csv').set_index('station')
for row in (res/'mapreduce_station.tsv').read_text().splitlines():
    st,vals=row.split()
    total,n,h=map(float,vals.split(','))
    check(hive.loc[st,'n']==n and hive.loc[st,'heavy']==h and np.isclose(hive.loc[st,'mean_pm25'],total/n),f'Hive and local MapReduce agree at {st}')
p=read('prepare')
check(p['model_rows']+p['dropped_warmup']+p['dropped_no_label']==len(raw) and p['null_features']==0,'Row reconciliation and complete features')
e=read('evaluation')
test=raw[raw.ts>='2016-03-01'].reset_index(drop=True)
pred=pd.read_parquet(root/'lake/pred/RF_test').sort_values(['station','ts']).reset_index(drop=True)
check((test.station.to_numpy()==pred.station.to_numpy()).all() and (test.ts==pred.ts).all(),'Identical raw and forecast timeline')
actual=test.groupby('station')['PM2.5'].shift(-6)
check(np.allclose(actual,pred.pm25_fut,equal_nan=True),'All future concentrations align at exactly six hours')
alerts=pred.p>=e['thresholds']['RF_alert']
positive=actual>150
valid=actual.notna()
record=e['table']['RF (alert policy)']
for key,cond in [('tp',alerts&positive),('fp',alerts&~positive),('tn',~alerts&~positive),('fn',~alerts&positive)]:
    check(record[key]==int((valid&cond).sum()),key+' recomputed from raw measurements and scores')
events=[]
for st,g in test.groupby('station'):
    x=g['PM2.5']
    start=x.shift().rolling(6).max().le(150) & x.rolling(3).min().shift(-2).gt(150)
    for i in g.index[start]:
        hits=[k for k in range(6,0,-1) if alerts.iloc[i-k]]
        events.append((st,test.ts.iloc[i],max(hits,default=0)))
saved=pd.read_csv(res/'episodes.csv',parse_dates=['ts'])
check(events==list(saved.itertuples(index=False,name=None)) and len(events)==593,'All 593 events and individual warning times independently reproduced')
check(sum(h>0 for _,_,h in events)==record['ep_detected'],'Event detection count')
tr=read('transfer')
check(sorted(sum(tr['folds'],[]))==sorted(hive.index)==sorted(tr['seen'])==sorted(tr['unseen']),'Each site held out exactly once')
for model in ('RF','GBT','LR'):
    check((root/f'lake/models/{model}/metadata').exists(),model+' pipeline present')
if (res/'stream.json').exists():
    s=read('stream')
    check(s['parity_exact']==s['parity_n']==s['alerts_docs']==s['readings_in_db']==2016,'All replay scores agree with batch after delayed messages')
    check(len(read('stream_latency'))==168 and np.isclose(np.percentile(read('stream_latency'),95),s['p95']),'168 replay callbacks and matching p95')
(res/'verification.txt').write_text('\n'.join(checks)+'\n')
print(len(checks),'checks passed')

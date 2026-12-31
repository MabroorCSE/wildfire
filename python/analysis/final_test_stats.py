"""The final-test statistics: scores, 95 % intervals (resampling whole fires) and better/tied/worse counts. Fixed before the first final test.

    .venv/bin/python3 python/analysis/final_test_stats.py results/final_test_2_2026-12-30.csv nowet

The last argument picks the agents by a part of their name. All agents picked are averaged, so do not mix two versions.
"""
# Fixed before the run: average over delays (and over the 3 agents) per fire, then resample whole fires.
import csv,sys,random
R={}
for r in csv.DictReader(open(sys.argv[1])):
    if r['strategy'].startswith('agent') and len(sys.argv)>2 and sys.argv[2] not in r['strategy']: continue
    R.setdefault(r['strategy'],{})[int(r['seed']),float(r['delay_hours'])]=(int(r['cells_burned']),int(r['cells_to_come']),r['outcome'])
D=sorted({k[1] for k in next(iter(R.values()))}); S=sorted({k[0] for k in next(iter(R.values()))}); A=[n for n in R if n.startswith('agent')]; m=lambda v:sum(v)/len(v)
short=lambda n:n.split('/')[-2] if '/' in n else n
def per(names,ds): return [m([R[n][s,d][0] for n in names for d in ds]) for s in S]
def ci(a,b,ds):
    x=[p-q for p,q in zip(per(a,ds),per(b,ds))]; g=random.Random(0); q=sorted(m(g.choices(x,k=len(x))) for _ in range(10000)); return '%+.1f (%+.1f to %+.1f)'%(m(x),q[250],q[9750])
for n in R: print('%-22s burned %.1f to come %.1f'%(short(n),m([v[0] for v in R[n].values()]),m([v[1] for v in R[n].values()])),{o:sum(v[2]==o for v in R[n].values()) for o in('stopped','lost','burning')},'by delay',[(d,round(m([R[n][s,d][0] for s in S]),1),'lost',sum(R[n][s,d][2]=='lost' for s in S)) for d in D])
for base in('finish_cell','most_behind'):
    print('\nminus',base,'all three agents:',ci(A,[base],D),'| by delay',{d:ci(A,[base],[d]) for d in D}); [print('   ',short(n),ci([n],[base],D)) for n in A]
    k=[(R[n][x][0]<R[base][x][0],R[n][x][0]==R[base][x][0]) for n in A for x in R[n]]; print('    better/tied/worse of %d:'%len(k),sum(a for a,_ in k),sum(b for _,b in k),sum(not a and not b for a,b in k))

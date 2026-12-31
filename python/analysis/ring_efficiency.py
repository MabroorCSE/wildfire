"""How quickly and tightly each strategy closes the ring: drops per cell, repeats, wasted water.

    .venv/bin/python3 python/analysis/ring_efficiency.py /tmp/runs.pkl

Averages all agents called nowet. Needs the file(s) that record_runs.py writes, with the agents, finish_cell and most_behind in them.
"""
import pickle,sys
R=[r for p in sys.argv[1:] for r in pickle.load(open(p,'rb'))]; m=lambda v:sum(v)/max(1,len(v)); H=3600
G={}
for r in R: G.setdefault('agent (3 seeds)' if 'nowet' in r['name'] else r['name'],[]).append(r)
for n,g in G.items():
    per,again,rate,wasted,grow=[],[],[],[],[]
    for r in g:
        d=[x for x in r['steps'] if x['target'] and x['forecast']>0]
        if len(d)<12: continue
        c=[x['target'] for x in d]; per.append(len(c)/len(set(c))); again.append(m([a==b for a,b in zip(c,c[1:])]))
        t0=d[0]['t']; rate.append(len({x['target'] for x in d if x['t']<t0+H})); wasted.append(len(set(c)&set(r['ids']))/len(set(c)))
        at=[x['burned'] for x in r['steps'] if x['t']<=t0+2*H]; grow.append(at[-1]-r['arrival'])
    print('%-16s runs %d | drops per watered cell %.2f | next drop on same cell %.2f | different cells watered in 1st hour %.1f | watered cells that burned anyway %.3f | cells burned in first 2 h %.1f'%(n,len(per),m(per),m(again),m(rate),m(wasted),m(grow)))

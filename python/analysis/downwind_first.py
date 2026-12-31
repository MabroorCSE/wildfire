"""Does a strategy water the downwind side first, and build a connected line? (Wind from the north, as in all training fires.)

    .venv/bin/python3 python/analysis/downwind_first.py /tmp/runs.pkl

Needs the file(s) that record_runs.py writes, with the agents, finish_cell and most_behind in them.
"""
import pickle,sys
R=[r for p in sys.argv[1:] for r in pickle.load(open(p,'rb'))]; m=lambda v:sum(v)/max(1,len(v))
xy=lambda c:tuple(int(v) for v in c.split('_'))
G={}
for r in R: G.setdefault(r['name'],[]).append(r)
# wind blows to the south: downwind = smaller y. Position of a drop between the fire's top (0) and bottom (1) needs burned cells, so use the drops' own spread.
for n,g in G.items():
    first,last,touch,new=[],[],[],[]
    for r in g:
        d=[x for x in r['steps'] if x['target'] and x['forecast']>0]
        cells=list(dict.fromkeys(x['target'] for x in d))
        if len(cells)<12: continue
        cy=m([xy(c)[1] for c in cells]); k=len(cells)//3
        first.append(m([xy(c)[1]<cy for c in cells[:k]])); last.append(m([xy(c)[1]<cy for c in cells[-k:]]))
        t=[any(max(abs(xy(c)[0]-xy(o)[0]),abs(xy(c)[1]-xy(o)[1]))<=30 for o in cells[:i]) for i,c in enumerate(cells) if i]
        touch.append(m(t))
    print('%-13s runs %d | downwind half: first third of cells %.2f, last third %.2f | new cell touches an earlier watered cell %.2f'%(n,len(first),m(first),m(last),m(touch)))

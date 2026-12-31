"""How each strategy works on the tuning runs: scores with 95 % intervals, how far ahead it drops, drops near the map edge.

    .venv/bin/python3 python/analysis/behaviour.py /tmp/runs.pkl

Needs the file(s) that record_runs.py writes, with the agents, finish_cell and most_behind in them.
"""
import pickle,random,sys
R=[x for p in sys.argv[1:] for x in pickle.load(open(p,'rb'))]; H=3600; m=lambda v:sum(v)/max(1,len(v))
G={}
for r in R: G.setdefault(r['name'],{})[r['seed'],r['delay']]=r
def edge(c):
    x,y=(int(v) for v in c.split('_')); return min(x-500000,501170-x,y-5000000,5001170-y)//30
def ci(a,b):
    per=[m([a[s,d]-b[s,d] for d in(4,6,8)]) for s in range(1000,1040)]; g=random.Random(0); bs=sorted(m(g.choices(per,k=40)) for _ in range(10000)); return '%.1f (%.1f to %.1f)'%(m(per),bs[250],bs[9750])
bur={n:{k:r['burned'] for k,r in g.items()} for n,g in G.items()}
for n,g in G.items():
    act=[(r,x) for r in g.values() for x in r['steps'] if x['target'] and x['forecast']>0]; k=len(act)
    print('\n%s burned %.1f'%(n,m(bur[n].values())),{o:sum(r['outcome']==o for r in g.values()) for o in('stopped','lost','burning')},'by delay',[round(m([bur[n][s,d] for s in range(1000,1040)]),1) for d in(4,6,8)],'waits/fire %.1f'%m([sum(x['target'] is None for x in r['steps']) for r in g.values()]))
    print('  vs finish',ci(bur[n],bur['finish_cell']),' vs most_behind',ci(bur[n],bur['most_behind']))
    fr=sorted(x['time_to_fire']/H for _,x in act)
    print('  active drops/fire %.0f'%(k/120),'steps ahead',{i:round(m([x['steps']==i for _,x in act]),3) for i in(1,2,3,4)},'median h to fire %.2f'%fr[k//2],'median behind',sorted(x['cells_behind'] for _,x in act)[k//2],'most behind %.2f'%m([x['rank_behind']==0 for _,x in act]))
    print('  drops ON edge %.3f, within 2 cells %.3f'%(m([edge(x['target'])==0 for _,x in act]),m([edge(x['target'])<=2 for _,x in act])),'| runs with an edge drop',len({(r['seed'],r['delay']) for r,x in act if edge(x['target'])==0}),'| runs where fire stopped 1 cell from the edge',sum(min(map(edge,r['ids']))==1 for r in g.values()))
    print('  watered cells that burned anyway %.3f'%m([len(set(r['ids'])&{x['target'] for x in r['steps'] if x['target']})/max(1,len({x['target'] for x in r['steps'] if x['target']})) for r in g.values()]),'median contained after h %.1f'%sorted(next((x['t']/H-r['delay'] for x in r['steps'] if x['forecast']==0),99) for r in g.values())[60])

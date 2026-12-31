"""Simple rules that combine urgency with the land behind a cell, on the tuning runs. None comes close to the agent.

    PYTHONPATH=build/python .venv/bin/python3 python/analysis/simple_rules.py
"""
import sys,collections,random
sys.path[:0]=['build/python','python']
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, fire_env
H=3600
def score(p): return lambda th:max(th,key=lambda c:((1+c.cells_behind)/(c.time_to_fire/H+.05)**p,-c.time_to_fire))
def soonest_of_big(share):
    def f(th):
        top=max(c.cells_behind for c in th); return min((c for c in th if c.cells_behind>=share*top),key=lambda c:c.time_to_fire)
    return f
R={'behind (= most_behind)':(score(0),1),'behind/sqrt(time), stay':(score(.5),1),'behind/time, stay':(score(1),1),'behind/time, no stay':(score(1),0),'behind/time^2, stay':(score(2),1),'behind/time^2, no stay':(score(2),0),'soonest of top half, stay':(soonest_of_big(.5),1),'soonest of top half, no stay':(soonest_of_big(.5),0)}
def run(job):
    n,seed,delay=job; pick,stay=R[n]; env=fire_env.FireEnv(); f,info=env.reset(seed=seed,delay_hours=delay); last=None
    while f is not None:
        th=[c for c in f.cells if c.steps==1 and c.time_to_fire<=f.fire.time_left]
        ids=[c.cell_id for c in f.cells]
        if stay and any(c.cell_id==last for c in th): t=last
        else: t=pick(th).cell_id if th else None
        if t: last=t
        f,_,_,_,info=env.step(ids.index(t) if t else len(ids))
    env.close(); return n,seed,delay,info['cells_burned'],info['cells_to_come'],info['outcome']
if __name__=='__main__':
    J=[(n,s,h) for n in R for h in(8,6,4) for s in range(1000,1040)]
    with ProcessPoolExecutor(14,mp_context=mp.get_context('fork')) as p: O=list(p.map(run,J))
    for n in R:
        g=[o for o in O if o[0]==n]; print('%-30s burned %.1f to come %.1f'%(n,sum(o[3] for o in g)/120,sum(o[4] for o in g)/120),dict(collections.Counter(o[5] for o in g)),[round(sum(o[3] for o in g if o[2]==h)/40,1) for h in(4,6,8)])

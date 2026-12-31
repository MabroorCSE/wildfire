"""Play the 120 tuning runs (seeds 1000-1039 at 4, 6 and 8 h) and save every decision, for the other scripts here.

    PYTHONPATH=build/python .venv/bin/python3 python/analysis/record_runs.py /tmp/runs.pkl 14 nowet_seed0 nowet_seed1 nowet_seed2 finish_cell most_behind

Arguments: the output file, how many fires to play at once, then agents (folders in results/agent, their name must contain "seed") and rules.
"""
import sys,pickle
sys.path[:0]=['build/python','python']
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, torch, fire_env, agent_network as an, strategies
def run(job):
    name,seed,delay=job; torch.set_num_threads(1)
    env=fire_env.FireEnv(); f,info=env.reset(seed=seed,delay_hours=delay)
    agent='seed' in name
    if agent: net,fl=an.load_agent(f'results/agent/{name}/best.pt')
    else: rule=strategies.get_strategy(name)
    out=dict(name=name,seed=seed,delay=delay,arrival=info['cells_burned'],steps=[]); last=None
    while f is not None:
        ids=[c.cell_id for c in f.cells]
        if agent:
            with torch.no_grad(): a=int(net(an.make_batch([an.see(f,fl,None)]))[0][0].argmax())
        else:
            t=rule(env.sim,last); a=len(ids) if t is None else ids.index(t) if t in ids else -1
        rec=dict(t=env.sim.time(),target=None,burned=len(env.burned),forecast=f.fire.cells_forecast)
        if a==-1:
            last=t; _,_,over=env.sim.step([t]); env.burned=set(env.sim.ignited_cells()); env.facts=f=None if over else env.sim.facts(4); info=env._info(); continue
        if a<len(ids):
            c=f.cells[a]; last=rec['target']=c.cell_id
            for k in 'steps time_to_fire cells_behind soaked_neighbours steps_to_edge is_last_target'.split(): rec[k]=getattr(c,k)
            rec['rank_behind']=sum(x.cells_behind>c.cells_behind for x in f.cells)
        out['steps'].append(rec); f,_,_,_,info=env.step(a)
    out.update(burned=info['cells_burned'],outcome=info['outcome'],ids=sorted(env.burned)); env.close(); return out
if __name__=='__main__':
    jobs=[(n,s,d) for d in (8,6,4) for n in sys.argv[3:] for s in range(1000,1040)]
    with ProcessPoolExecutor(int(sys.argv[2]),mp_context=mp.get_context('fork')) as p: R=list(p.map(run,jobs))
    pickle.dump(R,open(sys.argv[1],'wb'))

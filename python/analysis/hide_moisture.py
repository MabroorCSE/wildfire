"""Hide or cap the moisture fact in agents that were trained with it: do they still get stuck?

    PYTHONPATH=build/python .venv/bin/python3 python/analysis/hide_moisture.py

Needs results/agent/charge_no_map_seed2/latest.pt.
"""
import sys,collections
sys.path[:0]=['build/python','python']
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, torch, numpy as np, fire_env, agent_network as an
N={'first seed2 end':'results/agent/charge_no_map_seed2/latest.pt','new seed0':'results/agent/loopfix_seed0/best.pt','new seed1':'results/agent/loopfix_seed1/best.pt','new seed2':'results/agent/loopfix_seed2/best.pt'}
def run(job):
    who,mode,seed,delay=job; torch.set_num_threads(1); net,fl=an.load_agent(N[who]); col=fl.cell.index('moisture')
    env=fire_env.FireEnv(); f,info=env.reset(seed=seed,delay_hours=delay)
    while f is not None:
        d=an.see(f,fl,None)
        if mode!='as is':
            c=d.cells.copy(); c[:,col]=15/50 if mode=='hidden' else np.minimum(c[:,col],float(mode)/50); d=an.Decision(c,d.fire,d.links)
        with torch.no_grad(): a=int(net(an.make_batch([d]))[0][0].argmax())
        f,_,_,_,info=env.step(a)
    env.close(); return who,mode,info['cells_burned'],info['cells_to_come'],info['outcome']
if __name__=='__main__':
    M=('as is','hidden','25','40')
    J=[(w,m,s,h) for w in N for m in M for h in(8,6,4) for s in range(1000,1040)]
    with ProcessPoolExecutor(14,mp_context=mp.get_context('fork')) as p: R=list(p.map(run,J))
    for w in N:
        for m in M:
            g=[r for r in R if r[:2]==(w,m)]; print('%-16s %-7s burned %.1f to come %.1f'%(w,m,sum(r[2] for r in g)/120,sum(r[3] for r in g)/120),dict(collections.Counter(r[4] for r in g)))

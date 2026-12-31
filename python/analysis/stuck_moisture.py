"""How moisture changes the first agents' scores, and how wet cells get in training-style play and when stuck.

    PYTHONPATH=build/python .venv/bin/python3 python/analysis/stuck_moisture.py

Needs results/agent/charge_no_map_seed2/latest.pt.
"""
import sys,math
sys.path[:0]=['build/python','python',sys.path[0]]
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, torch, fire_env, agent_network as an
from stuck_cause import NETS,pick
LV=[5,10,20,30,50,100,150,200,250]
def run(job):
    who,mode,seed=job; torch.set_num_threads(1); torch.manual_seed(seed); net,fl=an.load_agent(NETS[who]); col=fl.cell.index('moisture')
    env=fire_env.FireEnv(); f,info=env.reset(seed=seed,delay_hours=8); wet=[]; top=[]; curve=[]; k=0
    while f is not None:
        d=an.see(f,fl,None); sc=pick(net,d); a=int(torch.distributions.Categorical(logits=sc).sample()) if mode=='sample' else int(sc.argmax())
        if f.fire.still_spreading and a<len(f.cells):
            wet.append(f.cells[a].moisture); top.append(max(c.moisture for c in f.cells))
            if k%20==0:
                row=[]
                for v in LV:
                    c=d.cells.copy(); c[a,col]=v/50; row.append(float(pick(net,an.Decision(c,d.fire,d.links))[a]-sc[a]))
                curve.append(row)
            k+=1
        f,_,_,_,info=env.step(a)
    env.close(); return who,mode,wet,top,curve
if __name__=='__main__':
    J=[(w,m,s) for w,m in(('bad','top'),('bad','sample'),('bad_saved','top'),('seed0','top'),('seed1','top')) for s in range(1000,1020)]
    with ProcessPoolExecutor(14,mp_context=mp.get_context('fork')) as p: R=list(p.map(run,J,chunksize=1))
    q=lambda v:[round(sorted(v)[min(len(v)-1,int(len(v)*x))],1) for x in(.5,.9,.99,1)]
    for g in dict.fromkeys(r[:2] for r in R):
        r=[x for x in R if x[:2]==g]; c=[y for x in r for y in x[4]]
        print(g,'chosen cell moisture %% (median,90%%,99%%,max)',q([y for x in r for y in x[2]]),'wettest cell on list',q([y for x in r for y in x[3]])); print('   score change if chosen cell had moisture',{l:round(sum(y[i] for y in c)/len(c),1) for i,l in enumerate(LV)})

"""Which kinds of cells the final agents prefer, among the threatened cells touching the fire.

    PYTHONPATH=build/python .venv/bin/python3 python/analysis/cell_preferences.py
"""
import sys,math
sys.path[:0]=['build/python','python']
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, torch, numpy as np, fire_env, agent_network as an
K={'soonest':lambda c:-c.time_to_fire,'most behind':lambda c:c.cells_behind,'few burnable nb':lambda c:-c.burnable_neighbours,'many burnable nb':lambda c:c.burnable_neighbours,'many soaked nb':lambda c:c.soaked_neighbours,'few burning nb':lambda c:-c.burning_neighbours,'many burning nb':lambda c:c.burning_neighbours,'downwind of fire':lambda c:c.downwind_from_fire,'upwind of fire':lambda c:-c.downwind_from_fire,'near last drop':lambda c:-math.hypot(c.downwind_from_last_drop,c.sideways_from_last_drop),'far sideways':lambda c:abs(c.sideways_from_fire),'near centre':lambda c:-math.hypot(c.downwind_from_fire,c.sideways_from_fire)}
def run(job):
    s,seed,delay=job; torch.set_num_threads(1); net,fl=an.load_agent(f'results/agent/nowet_seed{s}/best.pt')
    env=fire_env.FireEnv(); f,_=env.reset(seed=seed,delay_hours=delay); out=[]
    while f is not None:
        with torch.no_grad(): a=int(net(an.make_batch([an.see(f,fl,None)]))[0][0].argmax())
        th=[c for c in f.cells if not math.isinf(c.time_to_fire) and c.steps==1]
        if f.fire.still_spreading and a<len(f.cells) and f.cells[a] in th if False else (f.fire.still_spreading and a<len(f.cells) and len(th)>1):
            c=f.cells[a]; ok=(not math.isinf(c.time_to_fire)) and c.steps==1; row=[ok,len(th)]
            if ok:
                for k in K.values():
                    v=np.array([k(x) for x in th]); me=k(c); row.append(((v>me).sum()+.5*((v==me).sum()-1))/(len(th)-1))   # 0 = ranks first
                row+= [c.time_to_fire/3600,min(x.time_to_fire for x in th)/3600]
            out.append(row)
        f,_,_,_,_=env.step(a)
    env.close(); return out
if __name__=='__main__':
    J=[(s,x,h) for s in(0,1,2) for h in(8,6) for x in range(1000,1040)]
    with ProcessPoolExecutor(14,mp_context=mp.get_context('fork')) as p: R=[r for o in p.map(run,J) for r in o]
    ok=[r for r in R if r[0]]; print('decisions',len(R),'on a threatened cell touching the fire %.3f'%(len(ok)/len(R)),'threatened cells listed, median',sorted(r[1] for r in ok)[len(ok)//2])
    for i,k in enumerate(K): print('%-18s average place among the threatened cells (0 first, 0.5 chance, 1 last): %.2f'%(k,np.mean([r[2+i] for r in ok])))
    print('h to fire: chosen median %.2f, soonest median %.2f'%(np.median([r[-2] for r in ok]),np.median([r[-1] for r in ok])))

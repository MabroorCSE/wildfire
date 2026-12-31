"""Why the first agent (seed 2, end of training) got stuck on one cell: change one fact at a time and see what frees it.

    PYTHONPATH=build/python .venv/bin/python3 python/analysis/stuck_cause.py

Needs results/agent/charge_no_map_seed2/latest.pt.
"""
import sys,collections,math
sys.path[:0]=['build/python','python']
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, torch, numpy as np, fire_env, agent_network as an
P='results/agent/charge_no_map_seed'; NETS={'bad':P+'2/latest.pt','bad_saved':P+'2/best.pt','seed0':P+'0/best.pt','seed1':P+'1/best.pt'}
def pick(net,d):
    with torch.no_grad(): return net(an.make_batch([d]))[0][0]
def run(job):
    mode,seed,delay=job; torch.set_num_threads(1); torch.manual_seed(seed)
    nets={k:an.load_agent(p) for k,p in NETS.items()}; net,fl=nets['bad']; ci={n:i for i,n in enumerate(fl.cell)}; fi={n:i for i,n in enumerate(fl.fire)}
    env=fire_env.FireEnv(); f,info=env.reset(seed=seed,delay_hours=delay); st=collections.Counter(); prob=[]; first=None; streak=best=0
    while f is not None:
        d=an.see(f,fl,None); sc=pick(net,d); safe=[math.isinf(c.time_to_fire) for c in f.cells]; n=len(safe)
        if mode=='sample': a=int(torch.distributions.Categorical(logits=sc).sample())
        else:
            if mode in('no_safe_repeat','no_safe') and f.fire.still_spreading:
                for i,c in enumerate(f.cells):
                    if safe[i] and (mode=='no_safe' or c.is_last_target): sc[i]=-math.inf
            a=int(sc.argmax())
        bad=a<n and safe[a] and f.fire.still_spreading; stuck=bad and f.cells[a].is_last_target
        streak=streak+1 if stuck else 0; best=max(best,streak)
        if mode=='top' and stuck:
            st['stuck']+=1; p=sc.softmax(0); prob.append(float(p[a])); first=first if first is not None else env.sim.time()/3600-delay
            st['threatened cells listed']+=any(not s for s in safe)
            def test(name,cells=None,fire=None):
                c,g=d.cells.copy(),d.fire.copy()
                for k,v in (cells or {}).items(): c[:,ci[k]]=v
                for k,v in (fire or {}).items(): g[fi[k]]=v
                b=int(pick(net,an.Decision(c,g,d.links)).argmax()); st['freed: '+name]+= b<n and not safe[b]; st['moves: '+name]+= b!=a
            test('not last target',{'is last target':0}); test('last drop place hidden',{'downwind of last drop':0,'sideways of last drop':0})
            test('both',{'is last target':0,'downwind of last drop':0,'sideways of last drop':0})
            test('fire facts: ignited last hour = 5 cells',fire={'ignited last hour':math.log1p(5)/math.log(1000)}); test('time left = 14 h',fire={'time left':.7})
            for k in('moisture','can burn again','soaked neighbours','fire arrives','drops before fire','burning neighbours','steps from fire'): 
                c=d.cells.copy(); c[a,ci[k]]=float(np.median(d.cells[[i for i in range(n) if not safe[i]] or [a],ci[k]])); b=int(pick(net,an.Decision(c,d.fire,d.links)).argmax()); st['freed: own '+k+' like a threatened cell']+= b<n and not safe[b]; st['moves: own '+k+' like a threatened cell']+= b!=a
            for k in('bad_saved','seed0','seed1'):
                m,l=nets[k]; b=int(pick(m,an.see(f,l,None)).argmax()); st['other net picks a threatened cell: '+k]+= b<n and not safe[b]
        if f.fire.still_spreading: st['spreading decisions']+=1; st['drops on a safe cell']+=bad
        f,_,_,_,info=env.step(a)
    env.close(); return mode,(seed,delay),info['outcome'],info['cells_burned'],info['cells_to_come'],st,prob,first,best
if __name__=='__main__':
    J=[(m,s,h) for m in('top','sample','no_safe_repeat','no_safe') for h in(8,6,4) for s in range(1000,1040)]
    with ProcessPoolExecutor(14,mp_context=mp.get_context('fork')) as p: R=list(p.map(run,J))
    for m in('top','sample','no_safe_repeat','no_safe'):
        g=[r for r in R if r[0]==m]; s=sum((r[5] for r in g),collections.Counter())
        print('%-15s burned %.1f to come %.1f'%(m,sum(r[3] for r in g)/120,sum(r[4] for r in g)/120),dict(collections.Counter(r[2] for r in g)),'| safe-cell drops while spreading %d of %d'%(s['drops on a safe cell'],s['spreading decisions']),'| longest streaks',sorted((r[8] for r in g),reverse=True)[:6])
        if m=='top':
            n=s['stuck']; print('  stuck decisions',n,'in runs',sum(r[8]>0 for r in g),', streak>=10 in',sum(r[8]>=10 for r in g)); q=sorted(x for r in g for x in r[6]); print('  chance of its pick: min/10%%/median %.3f %.3f %.3f'%(q[0],q[len(q)//10],q[len(q)//2]),'| hours after arrival, median',sorted(r[7] for r in g if r[7] is not None)[len([1 for r in g if r[7] is not None])//2])
            for k,v in s.items():
                if k not in('stuck','spreading decisions','drops on a safe cell'): print('   %-62s %.3f'%(k,v/n))

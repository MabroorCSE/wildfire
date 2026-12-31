"""Was the reward the cause of the stuck choice? "waste": what useless drops cost. "play": did wetter picks turn out better?

    PYTHONPATH=build/python .venv/bin/python3 python/analysis/stuck_reward.py waste

Needs results/agent/charge_no_map_seed2/latest.pt.
"""
import sys,math,random
sys.path[:0]=['build/python','python',sys.path[0]]
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, torch, fire_env, agent_network as an
from stuck_cause import NETS
m=lambda v:sum(v)/max(1,len(v))
def waste(job):   # force N drops on the safe cell it just watered, then let it play on as in training
    N,seed,rep=job; torch.set_num_threads(1); torch.manual_seed(seed*10+rep); net,fl=an.load_agent(NETS['bad']); env=fire_env.FireEnv(); f,info=env.reset(seed=seed,delay_hours=8); left=None; tgt=None
    while f is not None:
        with torch.no_grad(): sc=net(an.make_batch([an.see(f,fl,None)]))[0][0]
        a=int(torch.distributions.Categorical(logits=sc).sample())
        if left is None and f.fire.still_spreading:
            t=[i for i,c in enumerate(f.cells) if c.is_last_target and math.isinf(c.time_to_fire)]
            if t: left=N; tgt=f.cells[t[0]].cell_id
        if left:
            t=[i for i,c in enumerate(f.cells) if c.cell_id==tgt]
            if t: a=t[0]
            left-=1
        f,_,_,_,info=env.step(a)
    env.close(); return N,seed,info['cells_burned']+info['cells_to_come'],left is not None
def play(job):    # plain training-style play; every decision with what followed it
    who,seed,rep,h=job; torch.set_num_threads(1); torch.manual_seed(seed*10+rep); net,fl=an.load_agent(NETS[who]); col=fl.cell.index('moisture'); env=fire_env.FireEnv(); f,info=env.reset(seed=seed,delay_hours=h); D=[]; G=0
    while f is not None:
        d=an.see(f,fl,None)
        with torch.no_grad():
            sc,v=net(an.make_batch([d])); sc=sc[0]; p=sc.softmax(0); c2=d.cells.copy(); c2[:,col]+=10/50; s2=net(an.make_batch([an.Decision(c2,d.fire,d.links)]))[0][0]
        a=int(torch.distributions.Categorical(logits=sc).sample()); n=len(f.cells); x=f.cells[a] if a<n else None
        base=float((p[:n]*torch.tensor([c.moisture for c in f.cells])).sum()/p[:n].sum()) if n else 0
        safe=[math.isinf(c.time_to_fire) for c in f.cells]; g=[float(s2[i]-sc[i]) for i in range(n)]
        r=[f.fire.still_spreading,x.moisture if x else None,base,float(v[0]),m([g[i] for i in range(n) if safe[i]]),m([g[i] for i in range(n) if not safe[i]]),any(not s for s in safe),safe[a] if x else None]
        f,rew,_,_,info=env.step(a); D.append((r,rew))
    env.close(); out=[]
    for r,rew in reversed(D): G+=rew; out.append((*r,G))
    return who,seed,out
if __name__=='__main__':
    ctx=mp.get_context('fork')
    if sys.argv[1]=='waste':
        J=[(N,s,k) for N in(100,30,10,3,1,0) for s in range(1000,1040) for k in(0,1)]
        with ProcessPoolExecutor(7,mp_context=ctx) as p: R=list(p.map(waste,J))
        B={}
        for N,s,c,_ in R: B.setdefault(N,{}).setdefault(s,[]).append(c)
        print('runs where a safe drop could be forced',sum(r[3] for r in R if r[0]==0),'of 80')
        for N in(1,3,10,30,100):
            x=[m(B[N][s])-m(B[0][s]) for s in B[0]]; g=random.Random(0); q=sorted(m(g.choices(x,k=40)) for _ in range(5000)); print('%3d wasted drops (about %.1f h): cost %+.1f cells (%+.1f to %+.1f)'%(N,N*.051,m(x),q[125],q[4875]))
    else:
        J=[(w,s,k,h) for w in('bad_saved','bad') for h in(8,5) for s in range(1000,1040) for k in(0,1)]
        with ProcessPoolExecutor(7,mp_context=ctx) as p: R=list(p.map(play,J))
        for w in('bad_saved','bad'):
            g=[(s,r) for who,s,o in R if who==w for r in o]; act=[r for _,r in g if r[0]]; aft=[r for _,r in g if not r[0]]; print('\n',w,': decisions after the fire is stopped %.0f%%'%(100*len(aft)/len(g)))
            for nme,z,flag in(('while spreading',act,True),('after stopped',aft,False)):
                wet=[r[1] for r in z if r[1] is not None]; print('  %-16s'%nme,'mean score change for +10 %% moisture: safe cells %+.2f, threatened %+.2f'%(m([r[4] for r in z]),m([r[5] for r in z if r[6]])),'| chosen moisture median %.0f, 99%% %.0f, max %.0f'%(sorted(wet)[len(wet)//2],sorted(wet)[int(.99*len(wet))],max(wet)))
                # did wetter-than-usual picks turn out better than the network expected? result minus expectation, in cells, by fire
                per={}
                for s,r in g:
                    if r[0]==flag and r[1] is not None: per.setdefault(s,[]).append((r[1]-r[2],r[8]-100*r[3] if abs(r[3])<50 else r[8]-r[3]))
                def slope(P): 
                    P=[q for q in P]; mx=m([a for a,_ in P]); my=m([b for _,b in P]); return 10*sum((a-mx)*(b-my) for a,b in P)/max(1e-9,sum((a-mx)**2 for a,_ in P))
                ks=list(per); rg=random.Random(0); bs=sorted(slope([q for s in rg.choices(ks,k=len(ks)) for q in per[s]]) for _ in range(300)); print('     result vs expectation when picking 10%% wetter than usual: %+.2f cells (%+.2f to %+.2f)'%(slope([q for s in ks for q in per[s]]),bs[7],bs[292]))

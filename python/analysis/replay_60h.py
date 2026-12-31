"""Replay the recorded runs to 60 h, with the helicopter stopping at 20 h: does a stopped fire grow again?

    PYTHONPATH=build/python .venv/bin/python3 python/analysis/replay_60h.py /tmp/runs.pkl

Replays the agents and most_behind.
"""
import sys,pickle,tempfile
sys.path[:0]=['build/python','python']
import multiprocessing as mp, compare_strategies as cs, random_fires, wildfire_env
cells=random_fires.load_cells(cs.MAP_PATH)
def run(a):
    r,d=a
    e=wildfire_env.WildfireEnvironment(cs.fire_config_path(d,r['seed']),216000.0,cells_per_decision=len(cells)+1,weather=cs.weather_of_fire(cells,r['seed']),first_order_delay=r['delay']*3600.0)
    bad=0; over=False
    for x in r['steps']:
        bad+=abs(e.time()-x['t'])>1 or len(e.ignited_cells())!=x['burned']
        _,_,over=e.step([x['target']] if x['target'] else [])
        if over: break
    while not over: _,_,over=e.step([])
    out=(r['name'],r['seed'],r['delay'],r['outcome'],r['burned'],len(e.ignited_cells()),e.outcome(),bad); e.close(); return out
if __name__=='__main__':
    # recordings hold no 'target' for the few off-list drops of finish_cell, so only the agents and most_behind are replayed
    R=[r for f in sys.argv[1:] for r in pickle.load(open(f,'rb')) if r['name']!='finish_cell']
    with tempfile.TemporaryDirectory() as d:
        cs.write_fires(cs.MAP_PATH,range(1000,1040),d)
        with mp.get_context('fork').Pool(14) as p: O=p.map(run,[(r,d) for r in R],chunksize=2)
    for n in dict.fromkeys(o[0] for o in O):
        g=[o for o in O if o[0]==n]; m=lambda i:sum(o[i] for o in g)/120
        print('\n%s: burned %.1f at 20 h -> %.1f at 60 h | lost %d -> %d | replay mismatches %d'%(n,m(4),m(5),sum(o[3]=='lost' for o in g),sum(o[6]=='lost' for o in g),sum(o[7] for o in g)))
        print('  stopped at 20 h:',sum(o[3]=='stopped' for o in g),', of those grew later:',sum(o[3]=='stopped' and o[5]>o[4] for o in g))
        for o in g:
            if o[3]=='burning': print('  still burning at 20 h: fire',o[1],'delay',o[2],'burned',o[4],'->',o[5],o[6])

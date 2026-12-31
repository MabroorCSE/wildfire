"""compare_strategies.py with the wind from another direction (degrees it comes from). Same options, except --later-fires.

    WIND_FROM=90 PYTHONPATH=build/python:python .venv/bin/python3 python/analysis/wind_directions.py finish_cell --delays 6 --fires 40 --first-seed 1000 --out /tmp/wind_90.csv
"""
import os,random
import compare_strategies as cs, random_fires, wildfire_env
d=float(os.environ['WIND_FROM'])
def w(cells,seed):
    rng=random.Random(seed); random_fires.pick_start_cells(rng,cells,1); k=random_fires.random_weather(rng); k['wind_direction']=d; return wildfire_env.Weather(**k)
def run(job):
    cs.weather_of_fire=w; return cs._real(job)
cs._real=cs.run_fire; cs.run_fire=run; run.__module__='__main__'; run.__qualname__='run'
if __name__=='__main__': cs.main()

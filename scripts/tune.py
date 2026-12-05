import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sys, itertools, json, numpy as np, os
from espcl import runner
NEURAL=["Finetune","Cumulative","Joint","ER","ER-CB","ER-ACE","ER-ACE-CB","ER-CB-BFT","DER++","LwF","EWC","iCaRL","GDumb"]
jobs=[]
for fs in ["A","A+H"]:
  for m in NEURAL:
    for ms,ep,loss in itertools.product([0,300],[10,30],["ce","wce","bsm"]):
      for f in range(4):
        jobs.append(dict(protocol="P2",fold=f,method=m,seed=0,features=fs,cfg=dict(mem=200,min_steps=ms,epochs=ep,loss=loss),eval_on="val",tag="tune"))
  for m in ["SLDA","Replay-LGBM","Joint-LGBM"]:
    for f in range(4):
      jobs.append(dict(protocol="P2",fold=f,method=m,seed=0,features=fs,cfg=dict(mem=200),eval_on="val",tag="tune"))
print(len(jobs), flush=True)
runner.run_jobs(jobs,str(Path(__file__).resolve().parents[1] / "results" / "tune_val.jsonl"))

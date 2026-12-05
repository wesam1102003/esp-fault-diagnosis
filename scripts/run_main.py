"""Main benchmark grid. Uses the configuration frozen by scripts/tune.py (results/frozen_config.json).

Usage: python scripts/run_main.py <block> [n_jobs]
Blocks: main | p2r | p5 | p7 | buffer | imbalance | features | order
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from espcl import runner  # noqa: E402

FROZEN = json.load(open(ROOT / "results" / "frozen_config.json"))
FS = FROZEN["features"]
METHODS = FROZEN["methods"]          # {method: cfg}
SEEDS = [0, 1, 2]
NFOLDS = {"P1": 5, "P2": 4, "P2R": 20, "P3": 11, "P4": 10, "P5_10": 4, "P5_25": 4, "P5_50": 4,
          "P7_5shot": 11}
TOP = FROZEN.get("top", list(METHODS))


def jobs_for(protocols, methods, seeds=SEEDS, tag="main", features=FS, cfg_over=None, **extra):
    out = []
    for p in protocols:
        for m in methods:
            cfg = dict(METHODS[m]); cfg.update(cfg_over or {})
            for s in seeds:
                for f in range(NFOLDS[p]):
                    out.append(dict(protocol=p, fold=f, method=m, seed=s, features=features, cfg=cfg,
                                    tag=tag, **extra))
    return out


def block(name):
    if name == "main":
        return jobs_for(["P1", "P2", "P3", "P4"], list(METHODS))
    if name == "p2r":
        return jobs_for(["P2R"], list(METHODS), seeds=[0], tag="p2r")
    if name == "p5":
        return jobs_for(["P5_10", "P5_25", "P5_50"], list(METHODS), seeds=[0, 1], tag="p5")
    if name == "p7":
        j = []
        for mode in ["none", "pbn", "pbn+fewshot"]:
            j += jobs_for(["P7_5shot"], TOP, seeds=[0], tag="p7", p7_mode=mode)
        return j
    if name == "buffer":
        j = []
        mem_methods = [m for m in TOP if m not in ("SLDA", "Joint-LGBM", "Joint", "Cumulative")]
        for mem in [50, 100, 500, 1000]:
            j += jobs_for(["P3"], mem_methods, seeds=[0], tag=f"buffer_{mem}", cfg_over={"mem": mem})
        return j
    if name == "imbalance":
        j = []
        neural = [m for m in TOP if m not in ("SLDA", "Replay-LGBM", "Joint-LGBM")]
        for loss in ["ce", "wce", "focal", "bsm"]:
            j += jobs_for(["P3"], neural, seeds=[0], tag=f"imb_{loss}", cfg_over={"loss": loss})
        for cw in [False, True]:
            j += jobs_for(["P3"], ["Replay-LGBM", "Joint-LGBM"], seeds=[0], tag=f"imb_cw{int(cw)}",
                          cfg_over={"class_weight": cw})
        return j
    if name == "features":
        j = []
        for fs in ["A", "A+H", "A+H+BINS"]:
            j += jobs_for(["P3"], TOP, seeds=[0], tag=f"feat_{fs}", features=fs)
        return j
    if name == "plastic":
        # same lower-bound / regularisation methods with a config that actually learns each new
        # class (300+ steps per stage): exposes the 'no-plasticity shortcut' of the val-selected config
        return jobs_for(["P2", "P3"], ["Finetune", "EWC", "LwF"], tag="plastic",
                        cfg_over={"min_steps": 300, "epochs": 30, "loss": "ce"})
    raise ValueError(name)


if __name__ == "__main__":
    name = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = block(name)
    print(name, len(jobs), "jobs", flush=True)
    out = ROOT / "results" / f"raw_{name}.jsonl"
    if out.exists():
        out.unlink()
    for i in range(0, len(jobs), 400):
        runner.run_jobs(jobs[i:i + 400], out, n_jobs=n_jobs)
        print(f"{min(i + 400, len(jobs))}/{len(jobs)}", flush=True)

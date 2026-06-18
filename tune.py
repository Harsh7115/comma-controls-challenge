import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import cma

MODEL = "./models/tinyphysics.onnx"
DATA = Path("./data")

X0    = [0.195, 0.10, -0.053, 0.15, 2.0]
SIGMA = 0.08
LOWER = [0.0,  0.0,  -0.30, -0.20, 0.0]
UPPER = [0.60, 0.40,  0.05,  0.60, 10.0]


def vec_to_gains(x):
    return {"P": float(x[0]), "I": float(x[1]), "D": float(x[2]),
            "FF_GAIN": float(x[3]), "LOOKAHEAD": int(round(np.clip(x[4], 0, 9))),
            "I_CLIP": 5.0}


def eval_gains(gains, seg_files):
    env = dict(os.environ)
    env["CTRL_GAINS"] = json.dumps(gains)
    runner = ("import json,sys,numpy as np;"
              "from tinyphysics import run_rollout;"
              "segs=json.loads(sys.argv[1]);"
              "costs=[run_rollout(s,'ff_lookahead','" + MODEL + "',False)[0]['total_cost'] for s in segs];"
              "print(float(np.mean(costs)))")
    out = subprocess.run([sys.executable, "-c", runner, json.dumps(seg_files)],
                         env=env, capture_output=True, text=True)
    if out.returncode != 0:
        return 1e6
    try:
        return float(out.stdout.strip().splitlines()[-1])
    except Exception:
        return 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_segs", type=int, default=100)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--popsize", type=int, default=8)
    args = ap.parse_args()

    seg_files = sorted(str(p) for p in DATA.glob("*.csv"))[: args.num_segs]
    print(f"Tuning on {len(seg_files)} segments, {args.iters} iters, popsize {args.popsize}")

    es = cma.CMAEvolutionStrategy(X0, SIGMA,
        {"bounds": [LOWER, UPPER], "popsize": args.popsize, "maxiter": args.iters, "verb_disp": 1})

    best_cost, best_gains = float("inf"), vec_to_gains(X0)
    it = 0
    while not es.stop():
        solutions = es.ask()
        costs = [eval_gains(vec_to_gains(x), seg_files) for x in solutions]
        es.tell(solutions, costs)
        gen_best = min(costs)
        if gen_best < best_cost:
            best_cost = gen_best
            best_gains = vec_to_gains(solutions[int(np.argmin(costs))])
        it += 1
        print(f"  iter {it:2d}  gen_best={gen_best:8.3f}  overall_best={best_cost:8.3f}")

    print("\n=== BEST ===")
    print(f"total_cost = {best_cost:.3f}")
    print("Paste these gains into controllers/ff_lookahead.py defaults:")
    print(json.dumps(best_gains, indent=2))


if __name__ == "__main__":
    main()

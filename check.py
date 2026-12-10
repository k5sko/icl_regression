#!/usr/bin/env python3
"""Quick W&B status check for cs182-proj/icl_regression."""

from collections import Counter

import wandb

PROJ = "cs182-proj/icl_regression"


def main() -> None:
    api = wandb.Api()

    print("=== RESULTS ARTIFACTS ===")
    for name in ["results-main", "results-adam_lr1e3", "results-muon_clean"]:
        try:
            art = api.artifact(f"{PROJ}/{name}:latest")
            print(f"  FOUND:   {name}:{art.version}  (created {art.created_at})")
        except Exception:
            print(f"  MISSING: {name}")

    print("\n=== MUON SWEEP RUNS (group=muon_lr_sweep) ===")
    sweep = list(api.runs(PROJ, filters={"group": "muon_lr_sweep"}, per_page=100))
    print(f"  Count: {len(sweep)}")
    for r in sorted(sweep, key=lambda x: x.name):
        s = dict(r.summary)
        m5 = s.get("mid_new_delta_ridge")
        m1 = s.get("final_new_delta_ridge")
        m5_str = f"{m5:.5f}" if isinstance(m5, (int, float)) else str(m5)
        m1_str = f"{m1:.5f}" if isinstance(m1, (int, float)) else str(m1)
        print(f"  {r.name:48s} state={r.state:8s} 500K={m5_str:>9s} 1M={m1_str:>9s}")

    print("\n=== COMPLETED E1 RUNS BY (opt, lr, aux_lr) ===")
    counts: Counter = Counter()
    for r in api.runs(PROJ, filters={"display_name": {"$regex": "^e1_"}}, per_page=200):
        if r.state != "finished":
            continue
        c = r.config.get("optim", {})
        counts[(c.get("name"), c.get("lr"), c.get("aux_lr"))] += 1
    for k, v in sorted(counts.items(), key=lambda kv: (str(kv[0][0]), float(kv[0][1] or 0), float(kv[0][2] or 0))):
        print(f"  {str(k):38s}: {v} runs")


if __name__ == "__main__":
    main()

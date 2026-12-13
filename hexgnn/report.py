"""Print Markdown tables of test results from run directories.

    python -m hexgnn.report runs/*
"""

import json
import sys
from pathlib import Path

NAMES = {"cnn": "CNN", "rescnn": "ResCNN", "hexgrid": "HexGridGNN", "shannon": "ShannonGNN",
         "shannon-rni": "ShannonGNN-RNI", "sage": "GraphSAGE"}


def _name(r):
    return NAMES[r["model"]] + (" (dissertation)" if r.get("config") == "dissertation" else "")


def main(argv=None):
    runs = [json.loads((Path(d) / "results.json").read_text()) for d in (argv or sys.argv[1:])]
    print("| Model | Parameters | Epoch | Top-1 | Top-3 | Policy loss | Value acc | Value MSE | ms/position |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        t = r["test"]
        print(f"| {_name(r)} | {r['parameters']:,} | {r['best_epoch']} | {t['policy_top1']:.3f} "
              f"| {t['policy_top3']:.3f} | {t['policy_loss']:.3f} | {t['value_acc']:.3f} "
              f"| {t['value_mse']:.3f} | {r['ms_per_position']:.2f} ({r['timing_device']}) |")
    stages = list(runs[0]["test"]["by_stage"]) if runs else []
    print()
    print("Top-1 policy accuracy by stage of the game:")
    print()
    print("| Model | " + " | ".join(stages) + " |")
    print("|---|" + "---|" * len(stages))
    for r in runs:
        cells = " | ".join(f"{r['test']['by_stage'][s]['policy_top1']:.3f}" for s in stages)
        print(f"| {_name(r)} | {cells} |")


if __name__ == "__main__":
    main()

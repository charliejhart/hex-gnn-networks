"""Print a Markdown table of test results from run directories.

    python -m hexgnn.report runs/*
"""

import json
import sys
from pathlib import Path

NAMES = {"cnn": "CNN", "hexgrid": "HexGridGNN", "shannon": "ShannonGNN",
         "shannon-rni": "ShannonGNN-RNI", "sage": "GraphSAGE"}


def main(argv=None):
    runs = [json.loads((Path(d) / "results.json").read_text()) for d in (argv or sys.argv[1:])]
    print("| Model | Parameters | Best epoch | Policy accuracy | Value accuracy |")
    print("|---|---|---|---|---|")
    for r in runs:
        t = r["test"]
        print(f"| {NAMES[r['model']]} | {r['parameters']:,} | {r['best_epoch']} "
              f"| {t['policy_acc']:.3f} | {t['value_acc']:.3f} |")


if __name__ == "__main__":
    main()

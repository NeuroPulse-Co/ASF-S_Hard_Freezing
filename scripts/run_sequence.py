"""
run_sequence.py – run one hard-freezing task sequence.

    python scripts/run_sequence.py --config configs/split_cifar100_conv6net.yaml --set scorer=l1 --set seed=43

Outputs go to $NP_RUN_DIR when the run is wrapped in `tools/record.py run` (the recommended way), else to
--out, else to outputs/adhoc/<timestamp>. $NP_SEED (set by record.py --seed) overrides the config seed unless
--set seed=… is given.
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hardfreeze import config  # noqa: E402
from hardfreeze.loop import run_sequence  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file (see configs/)")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    help="dotted.key=value override, repeatable (e.g. alloc.mode=asfs_grid)")
    ap.add_argument("--out", help="output directory (default: $NP_RUN_DIR or outputs/adhoc/<time>)")
    args = ap.parse_args()

    overrides = list(args.overrides)
    if os.environ.get("NP_SEED") and not any(o.startswith("seed=") for o in overrides):
        overrides.append(f"seed={os.environ['NP_SEED']}")
    cfg = config.load(args.config, overrides)
    out = args.out or os.environ.get("NP_RUN_DIR") or ROOT / "outputs" / "adhoc" / time.strftime("%Y%m%d-%H%M%S")
    print(f"output: {out}")
    run_sequence(cfg, out)


if __name__ == "__main__":
    main()

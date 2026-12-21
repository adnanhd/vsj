"""Table 21 from OUT/timing.csv, next to the values printed in the paper.

Per cell and arm: decision-layer forward and backward, complete step (ms) and peak memory (GB), mean +- sample std over
the finished seeds. The delta% line gives 100 (VSJ - native) / native of the means, measured and printed, and in its n
column the number of seeds on which native and VSJ trained on identical batches. --phases prints the parts the complete
step adds up to.
"""
import argparse
import csv
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("layer_fwd_ms", "layer_bwd_ms", "step_ms", "peak_rss_gb")
HEADS = ("forward ms", "backward ms", "step ms", "peak GB")
PARTS = ("pred_fwd_ms", "layer_fwd_ms", "layer_bwd_ms", "pred_bwd_opt_ms", "other_ms", "step_ms", "step_cpu_ms",
         "gap_ms", "peak_rss_gb", "load1_mean")


def fmt(values, field):
    """Times keep two decimals below 10 ms, one below 100 ms and none above; memory keeps two."""
    if not values:
        return "-"
    m = statistics.mean(values)
    d = 2 if field.endswith("_gb") or m < 10 else 1 if m < 100 else 0
    return "%.*f" % (d, m) + ("+-%.*f" % (d, statistics.stdev(values)) if len(values) > 1 else "")


def mean(text):
    return float(text.split("+-")[0]) if text not in ("", "-") else math.nan


def delta(native, vsj):
    if not native or math.isnan(native) or math.isnan(vsj):
        return "-"
    pct = 100.0 * (vsj - native) / native
    return "%+.0f" % pct if abs(pct) >= 10 else "%+.1f" % pct


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(HERE, "runs"))
    parser.add_argument("--phases", action="store_true", help="print the parts of the complete step")
    args = parser.parse_args()
    runs = {}
    for r in csv.DictReader(open(os.path.join(args.out, "timing.csv"))):
        runs.setdefault((r["cell"], r["arm"]), {})[r["seed"]] = r
    if args.phases:
        print("%-20s %-6s %2s" % ("cell", "arm", "n") + "".join("%11s" % k.rsplit("_", 1)[0] for k in PARTS))
        for (cell, arm), seeds in runs.items():
            print("%-20s %-6s %2d" % (cell, arm, len(seeds))
                  + "".join("%11.2f" % statistics.mean(float(r[k]) for r in seeds.values()) for k in PARTS))
        return
    print("%-20s %-7s %-4s" % ("cell", "arm", "n") + "".join("%-14s%-14s" % (h, "paper") for h in HEADS))
    for cell in json.load(open(os.path.join(HERE, "cells.json"))):
        native, vsj = runs.get((cell["cell"], "native"), {}), runs.get((cell["cell"], "vsj"), {})
        if not native and not vsj:
            continue
        got = {}
        for arm, seeds in (("native", native), ("vsj", vsj)):
            got[arm] = [fmt([float(r[f]) for r in seeds.values()], f) for f in FIELDS]
            print("%-20s %-7s %-4d" % (cell["cell"], arm, len(seeds))
                  + "".join("%-14s%-14s" % (g, p) for g, p in zip(got[arm], cell["paper"][arm])))
        same = sum(native[s]["inputs_crc32"] == vsj[s]["inputs_crc32"] != "" for s in set(native) & set(vsj))
        print("%-20s %-7s %-4s" % (cell["cell"], "delta%", "%d/%d" % (same, len(set(native) & set(vsj))))
              + "".join("%-14s%-14s" % (delta(mean(gn), mean(gv)), delta(mean(pn), mean(pv)))
                        for gn, gv, pn, pv in zip(got["native"], got["vsj"], cell["paper"]["native"],
                                                  cell["paper"]["vsj"])))


if __name__ == "__main__":
    main()

"""Collect run_rows.py outputs: test and validation regret (absolute, as printed in the paper), mean +- sample std over seeds, one line per cell."""
import argparse, csv, glob, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(HERE, "runs"))
args = ap.parse_args()
fmt = lambda v: "%.4f +- %.4f" % (st.mean(v), st.stdev(v)) if len(v) > 1 else ("%.4f" % v[0] if v else "-")
print("cell\tseeds\ttest_regret\tval_regret")
for r in json.load(open(os.path.join(HERE, "portfolio_rows.json"))):
    test, val = {}, {}
    for f in glob.glob(os.path.join(args.out, r["cell"], "Rslt", "*.csv")):
        if f.endswith("Regret.csv"):
            continue
        for x in csv.DictReader(open(f)):
            s = (x.get("seed") or "").strip()
            if s.isdigit():
                test[s], val[s] = float(x["test_abs_regret"]), float(x["val_abs_regret"])
    if test:
        k = sorted(test, key=int)
        print("%s\t%d\t%s\t%s" % (r["cell"], len(k), fmt([test[s] for s in k]), fmt([val[s] for s in k])))

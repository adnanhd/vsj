"""Collect run_rows.py outputs: test regret mean +- sample std over seeds, next to the reported value, and the validation
regret, which Tabs. 23-25 report (`../numbers.tsv`)."""
import argparse, csv, glob, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(HERE, "runs"))
args = ap.parse_args()
match = total = 0
fmt = lambda v: "%.4f+-%.4f" % (st.mean(v), st.stdev(v)) if len(v) > 1 else "%.4f (n=1)" % v[0]
print("%-4s %-10s %-18s %-18s %-18s" % ("tab", "row", "test", "reported", "validation"))
for r in json.load(open(os.path.join(HERE, "knapsack_rows.json"))):
    rows = {}
    for f in glob.glob(os.path.join(args.out, r["table"], r["row"], "Rslt", "*.csv")):
        if f.endswith("Regret.csv"):
            continue
        for x in csv.DictReader(open(f)):
            s = (x.get("seed") or "").strip()
            if s.isdigit():
                rows[s] = float(x["test_regret"]), float(x["val_regret"])
    if not rows:
        continue
    got, validation = [fmt(v) for v in zip(*[rows[s] for s in sorted(rows, key=int)])]
    total += 1; match += got == r["knapsack_test_regret"]
    print("%-4s %-10s %-18s %-18s %-18s %s" % (r["table"], r["row"], got, r["knapsack_test_regret"], validation,
                                               "" if got == r["knapsack_test_regret"] else "<-"))
print("\n%d/%d rows reproduce the reported value exactly" % (match, total))

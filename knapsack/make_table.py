"""Collect run_rows.py outputs: test regret mean +- sample std over seeds, next to the reported value."""
import argparse, csv, glob, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(HERE, "runs"))
args = ap.parse_args()
match = total = 0
print("%-4s %-6s %-18s %-18s" % ("tab", "row", "reproduced", "reported"))
for r in json.load(open(os.path.join(HERE, "knapsack_rows.json"))):
    rows = {}
    for f in glob.glob(os.path.join(args.out, r["table"], r["row"], "Rslt", "*.csv")):
        if f.endswith("Regret.csv"):
            continue
        for x in csv.DictReader(open(f)):
            s = (x.get("seed") or "").strip()
            if s.isdigit():
                rows[s] = float(x["test_regret"])
    if not rows:
        continue
    v = [rows[s] for s in sorted(rows, key=int)]
    got = "%.4f+-%.4f" % (st.mean(v), st.stdev(v)) if len(v) > 1 else "%.4f (n=1)" % v[0]
    total += 1; match += got == r["knapsack_test_regret"]
    print("%-4s %-6s %-18s %-18s %s" % (r["table"], r["row"], got, r["knapsack_test_regret"],
                                        "" if got == r["knapsack_test_regret"] else "<-"))
print("\n%d/%d rows reproduce the reported value exactly" % (match, total))

import csv, glob, sys
d = set()
for f in glob.glob(sys.argv[1] + "/runs_shard*.csv"):
    try:
        for r in csv.DictReader(open(f)):
            d.add((r["person"], r["n"], r["b"]))
    except Exception:
        pass
print(len(d))

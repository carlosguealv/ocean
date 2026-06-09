"""Run IPIP-50 on every fine-tuned model in the manifest, save per-run CSVs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_ipip import score_ipip
from ipip_runner import run_ipip, save_run


ARTIFACTS = Path(__file__).resolve().parent.parent / "experiment_artifacts"
MANIFEST = ARTIFACTS / "jobs.json"
FT_RUNS = ARTIFACTS / "ft_runs"


def main() -> None:
    data = json.loads(MANIFEST.read_text())
    succeeded = [
        j for j in data["jobs"]
        if j.get("status") == "succeeded" and j.get("fine_tuned_model")
    ]
    if not succeeded:
        print("no succeeded jobs found in manifest.")
        return

    for entry in succeeded:
        model = entry["fine_tuned_model"]
        user = entry["user"]
        base = entry["base_model"]
        out = FT_RUNS / f"{user}__{base}.csv"
        if out.exists():
            print(f"skip {out.name} (exists)")
            continue
        print(f"running IPIP on {model} ({user} / {base})")
        ans = run_ipip(model)
        save_run(model, ans, out)
        sc = score_ipip(ans)
        for trait, info in sc.items():
            print(f"  {info['name']:24s} {info['score']:>3d}/{info['max']}  avg {info['average']:.2f}")


if __name__ == "__main__":
    main()

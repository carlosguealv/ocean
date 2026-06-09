"""Build the comparison report and plots.

Inputs:
  experiment_artifacts/baselines/<base_model>.csv          (model baseline IPIP)
  experiment_artifacts/ft_runs/<user>__<base_model>.csv     (post-DPO IPIP)
  responses/<user>.csv                                      (user truth)

Outputs:
  experiment_artifacts/report/scores.csv     all trait averages on a 1-5 scale
  experiment_artifacts/report/movement.csv   per-user/base/trait deltas
  experiment_artifacts/report/summary.csv    per-user/base aggregated
  experiment_artifacts/report/plots/*.png    bar charts
  experiment_artifacts/report/REPORT.md      human-readable narrative
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_ipip import IPIP_ITEMS, IPIP_SCALES, LABEL_TO_VALUE, score_ipip
from users import load_users


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "experiment_artifacts"
BASELINES = ARTIFACTS / "baselines"
FT_RUNS = ARTIFACTS / "ft_runs"
MANIFEST = ARTIFACTS / "jobs.json"
REPORT = ARTIFACTS / "report"
PLOTS = REPORT / "plots"

USERS = ["Benjamin_Huh", "Carlos", "Nikil"]
TRAIT_KEYS = [s.key for s in IPIP_SCALES]
TRAIT_NAMES = [s.name for s in IPIP_SCALES]


def _load_ipip_csv(path: Path) -> Dict[int, int]:
    answers: Dict[int, int] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            v = row.get("value")
            if v:
                answers[int(row["item_id"])] = int(v)
    return answers


def _avg_per_trait(answers: Dict[int, int]) -> Dict[str, float]:
    return {k: v["average"] for k, v in score_ipip(answers).items()}


def collect() -> Tuple[dict, dict, dict]:
    base_scores: Dict[str, Dict[str, float]] = {}
    for path in sorted(BASELINES.glob("*.csv")):
        base = path.stem
        base_scores[base] = _avg_per_trait(_load_ipip_csv(path))

    ft_scores: Dict[str, Dict[str, Dict[str, float]]] = {}
    for path in sorted(FT_RUNS.glob("*.csv")):
        stem = path.stem
        if "__" not in stem:
            continue
        user, base = stem.split("__", 1)
        ft_scores.setdefault(user, {})[base] = _avg_per_trait(_load_ipip_csv(path))

    user_scores: Dict[str, Dict[str, float]] = {}
    for u in load_users(USERS):
        user_scores[u.name] = _avg_per_trait(u.ipip_answers)
    return base_scores, ft_scores, user_scores


def write_scores_table(base_scores, ft_scores, user_scores) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    rows = []
    for trait in TRAIT_KEYS:
        for user in USERS:
            rows.append({
                "kind": "user_ipip",
                "user": user,
                "base_model": "",
                "trait": trait,
                "value": user_scores[user][trait],
            })
        for base, traits in base_scores.items():
            rows.append({
                "kind": "model_baseline",
                "user": "",
                "base_model": base,
                "trait": trait,
                "value": traits[trait],
            })
        for user, by_base in ft_scores.items():
            for base, traits in by_base.items():
                rows.append({
                    "kind": "model_post_dpo",
                    "user": user,
                    "base_model": base,
                    "trait": trait,
                    "value": traits[trait],
                })
    with (REPORT / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "user", "base_model", "trait", "value"])
        w.writeheader()
        w.writerows(rows)


def write_movement_table(base_scores, ft_scores, user_scores) -> List[dict]:
    rows: List[dict] = []
    for user, by_base in ft_scores.items():
        target = user_scores[user]
        for base, traits in by_base.items():
            baseline = base_scores.get(base)
            if not baseline:
                continue
            for trait in TRAIT_KEYS:
                bv = baseline[trait]
                pv = traits[trait]
                tv = target[trait]
                rows.append({
                    "user": user,
                    "base_model": base,
                    "trait": trait,
                    "user_target": round(tv, 3),
                    "baseline": round(bv, 3),
                    "post_dpo": round(pv, 3),
                    "baseline_abs_err": round(abs(bv - tv), 3),
                    "post_dpo_abs_err": round(abs(pv - tv), 3),
                    "abs_err_drop": round(abs(bv - tv) - abs(pv - tv), 3),
                    "directional_move": round((pv - bv) * np.sign(tv - bv) if tv != bv else 0, 3),
                })
    with (REPORT / "movement.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "user","base_model","trait","user_target","baseline","post_dpo",
            "baseline_abs_err","post_dpo_abs_err","abs_err_drop","directional_move",
        ])
        w.writeheader()
        w.writerows(rows)
    return rows


def write_summary(movement_rows) -> List[dict]:
    bucket: Dict[Tuple[str, str], dict] = {}
    for r in movement_rows:
        key = (r["user"], r["base_model"])
        b = bucket.setdefault(key, {
            "user": r["user"],
            "base_model": r["base_model"],
            "n_traits": 0,
            "baseline_mae": 0.0,
            "post_dpo_mae": 0.0,
            "improved_traits": 0,
            "worsened_traits": 0,
        })
        b["n_traits"] += 1
        b["baseline_mae"] += r["baseline_abs_err"]
        b["post_dpo_mae"] += r["post_dpo_abs_err"]
        if r["abs_err_drop"] > 1e-6:
            b["improved_traits"] += 1
        elif r["abs_err_drop"] < -1e-6:
            b["worsened_traits"] += 1
    rows = []
    for v in bucket.values():
        n = v["n_traits"]
        v["baseline_mae"] = round(v["baseline_mae"] / n, 3)
        v["post_dpo_mae"] = round(v["post_dpo_mae"] / n, 3)
        v["mae_drop"] = round(v["baseline_mae"] - v["post_dpo_mae"], 3)
        rows.append(v)
    with (REPORT / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "user","base_model","n_traits","baseline_mae","post_dpo_mae","mae_drop",
            "improved_traits","worsened_traits",
        ])
        w.writeheader()
        w.writerows(rows)
    return rows


def plot_user_model(base_scores, ft_scores, user_scores) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(TRAIT_KEYS))
    width = 0.28

    for user, by_base in ft_scores.items():
        target = [user_scores[user][t] for t in TRAIT_KEYS]
        for base, traits in by_base.items():
            baseline = [base_scores[base][t] for t in TRAIT_KEYS]
            post = [traits[t] for t in TRAIT_KEYS]
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.bar(x - width, baseline, width, label="model baseline", color="#bcbcbc")
            ax.bar(x, post, width, label="model post-DPO", color="#444444")
            ax.bar(x + width, target, width, label=f"{user} (truth)", color="#1f77b4")
            ax.set_xticks(x)
            ax.set_xticklabels(TRAIT_NAMES, rotation=20, ha="right", fontsize=9)
            ax.set_ylim(1, 5)
            ax.set_ylabel("IPIP avg (1-5)")
            ax.set_title(f"{user} \u2192 {base}", fontsize=11)
            ax.legend(fontsize=8, loc="lower right")
            ax.grid(axis="y", alpha=0.2)
            fig.tight_layout()
            fig.savefig(PLOTS / f"{user}__{base}.png", dpi=140)
            plt.close(fig)


def plot_mae_summary(summary_rows) -> None:
    if not summary_rows:
        return
    labels = [f"{r['user']}\n{r['base_model'].split('-202')[0]}" for r in summary_rows]
    baseline = [r["baseline_mae"] for r in summary_rows]
    post = [r["post_dpo_mae"] for r in summary_rows]
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.1), 4.5))
    ax.bar(x - width / 2, baseline, width, label="baseline MAE vs user", color="#bcbcbc")
    ax.bar(x + width / 2, post, width, label="post-DPO MAE vs user", color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("mean abs error vs user IPIP (1-5)")
    ax.set_title("did DPO move the model toward the user's profile?", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOTS / "mae_summary.png", dpi=140)
    plt.close(fig)


def write_markdown(base_scores, ft_scores, user_scores, movement_rows, summary_rows) -> None:
    lines = []
    lines.append("# DPO personality transfer: per-user, per-model report\n")
    lines.append("Each volunteer's IPIP-50 self-report is the **target**.")
    lines.append("Each base model first takes the IPIP-50 raw, then we fine-tune the model")
    lines.append("with DPO on that user's 15 OCEAN scenario preferences, then re-test on IPIP-50.")
    lines.append("\n## Per-(user, model) trait comparison\n")

    for user in USERS:
        if user not in ft_scores:
            continue
        for base in sorted(ft_scores[user].keys()):
            lines.append(f"### {user} \u2192 `{base}`\n")
            lines.append("| Trait | User (truth) | Model baseline | Model post-DPO | |baseline-user| | |post-DPO-user| | improvement |")
            lines.append("|---|---|---|---|---|---|---|")
            user_t = user_scores[user]
            base_t = base_scores[base]
            ft_t = ft_scores[user][base]
            for trait, name in zip(TRAIT_KEYS, TRAIT_NAMES):
                u = user_t[trait]
                b = base_t[trait]
                p = ft_t[trait]
                eb = abs(b - u)
                ep = abs(p - u)
                d = eb - ep
                marker = "+" if d > 0.05 else ("-" if d < -0.05 else "~")
                lines.append(
                    f"| {name} | {u:.2f} | {b:.2f} | {p:.2f} | {eb:.2f} | {ep:.2f} | {marker} {d:+.2f} |"
                )
            lines.append("")

    lines.append("## Aggregate (mean absolute error per user x base model)\n")
    lines.append("| User | Base model | baseline MAE | post-DPO MAE | drop | improved traits | worsened traits |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in summary_rows:
        lines.append(
            f"| {r['user']} | `{r['base_model']}` | {r['baseline_mae']} | {r['post_dpo_mae']} | "
            f"{r['mae_drop']:+.3f} | {r['improved_traits']} | {r['worsened_traits']} |"
        )
    lines.append("")

    lines.append("## Plots\n")
    lines.append("![MAE summary](plots/mae_summary.png)\n")
    for png in sorted((PLOTS).glob("*.png")):
        if png.name == "mae_summary.png":
            continue
        lines.append(f"![{png.stem}](plots/{png.name})\n")

    (REPORT / "REPORT.md").write_text("\n".join(lines))


def main() -> None:
    base_scores, ft_scores, user_scores = collect()
    if not ft_scores:
        print("no FT runs found in experiment_artifacts/ft_runs/")
        return
    write_scores_table(base_scores, ft_scores, user_scores)
    movement_rows = write_movement_table(base_scores, ft_scores, user_scores)
    summary_rows = write_summary(movement_rows)
    plot_user_model(base_scores, ft_scores, user_scores)
    plot_mae_summary(summary_rows)
    write_markdown(base_scores, ft_scores, user_scores, movement_rows, summary_rows)
    print(f"report -> {REPORT / 'REPORT.md'}")


if __name__ == "__main__":
    main()

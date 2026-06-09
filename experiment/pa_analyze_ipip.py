"""Aggregate the IPIP-PA sweep into stats, plots, and a report.

Thin adaptation of pa_analyze.py for the IPIP variant. Same inputs/outputs and
same plots; the only substantive differences are (1) the degenerate-run signature
is a uniform 5-way distribution (P(chosen) ~ 0.2 on every item) rather than 0.5,
and (2) wording that reflects the 5-way one-hot KL over the 1..5 ratings.

Outputs (into experiment_artifacts/pa_ipip/):
  pa_summary.csv, pa_curves.png, pa_significance.png, PA_REPORT.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from users import list_response_names, RESPONSES_DIR

PA_DIR = Path(__file__).resolve().parent.parent / "experiment_artifacts" / "pa_ipip"
UNIFORM_P = 0.2  # random baseline for a 5-way choice; degenerate collapse signature


def load(pa_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_paths = sorted(pa_dir.glob("runs_shard*.csv"))
    item_paths = sorted(pa_dir.glob("items_shard*.csv"))
    if not run_paths or not item_paths:
        raise SystemExit(f"no IPIP-PA shard CSVs found in {pa_dir}")
    runs = pd.concat([pd.read_csv(p) for p in run_paths], ignore_index=True)
    items = pd.concat([pd.read_csv(p) for p in item_paths], ignore_index=True)
    # Forward + reverse workers (and earlier re-shardings) can both complete the
    # same (person,n,b); keep one copy so a rep is not double-counted.
    runs = runs.drop_duplicates(subset=["person", "n", "b"], keep="first").reset_index(drop=True)
    items = items.drop_duplicates(subset=["person", "n", "b", "item_id"], keep="first").reset_index(drop=True)
    return runs, items


def degenerate_runs(items: pd.DataFrame) -> pd.DataFrame:
    """Flag (person,n,b) runs whose DPO eval collapsed to the uniform 5-way
    distribution (P(chosen)~0.2 on every item) -- an OLMo forward-divergence
    artifact, not a real preference. Quarantine these from the statistics.
    """
    g = (items.assign(unif=(items.p_chosen_dpo.round(2) == UNIFORM_P))
              .groupby(["person", "n", "b"])["unif"].mean()
              .reset_index(name="frac_unif"))
    g["degenerate"] = g.frac_unif > 0.9
    return g


def summarize(runs: pd.DataFrame, items: pd.DataFrame, people: list[str]) -> pd.DataFrame:
    deg = degenerate_runs(items)
    bad = deg[deg.degenerate].set_index(["person", "n", "b"]).index
    runs = runs.set_index(["person", "n", "b"])
    runs["valid"] = ~runs.index.isin(bad)
    runs = runs.reset_index()
    out = []
    for person in people:
        base_vec = (items[(items.person == person)]
                    .drop_duplicates("item_id")
                    .sort_values("item_id")["p_chosen_base"].to_numpy())
        for n, gall in runs[runs.person == person].groupby("n"):
            g = gall[gall.valid]
            n_valid = len(g)
            if n_valid == 0:
                out.append({"person": person, "n": int(n), "reps": 0, "n_valid": 0,
                            "pa_item_mean": np.nan, "pa_item_lo": np.nan, "pa_item_hi": np.nan,
                            "pa_trait_mean": np.nan, "kl_item_base": gall["kl_item_base"].iloc[0],
                            "kl_item_dpo_mean": np.nan, "t_stat": np.nan, "t_pvalue": np.nan,
                            "ks_stat": np.nan, "ks_pvalue": np.nan,
                            "dpo_pchosen_mean": np.nan, "base_pchosen_mean": np.nan})
                continue
            pa_item = g["pa_item"].to_numpy()
            pa_trait = g["pa_trait"].to_numpy()

            if n_valid < 2 or np.allclose(pa_item.std(), 0):
                t_stat, t_p = np.nan, np.nan
            else:
                t_stat, p_two = stats.ttest_1samp(pa_item, 0.0)
                t_p = p_two / 2 if t_stat > 0 else 1 - p_two / 2

            valid_b = set(g["b"].tolist())
            dpo_vec = items[(items.person == person) & (items.n == n)
                            & (items.b.isin(valid_b))]["p_chosen_dpo"].to_numpy()
            ks_stat, ks_p = stats.ks_2samp(base_vec, dpo_vec)

            lo, hi = np.percentile(pa_item, [2.5, 97.5])
            out.append({
                "person": person, "n": int(n), "reps": len(gall), "n_valid": n_valid,
                "pa_item_mean": pa_item.mean(), "pa_item_lo": lo, "pa_item_hi": hi,
                "pa_trait_mean": pa_trait.mean(),
                "kl_item_base": g["kl_item_base"].iloc[0],
                "kl_item_dpo_mean": g["kl_item_dpo"].mean(),
                "t_stat": t_stat, "t_pvalue": t_p,
                "ks_stat": ks_stat, "ks_pvalue": ks_p,
                "dpo_pchosen_mean": dpo_vec.mean(), "base_pchosen_mean": base_vec.mean(),
            })
    return pd.DataFrame(out).sort_values(["person", "n"]).reset_index(drop=True)


def plot_curves(s: pd.DataFrame, people: list[str], pa_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    for person in people:
        d = s[s.person == person]
        x = d.n.to_numpy()
        axes[0].plot(x, d.pa_item_mean.to_numpy(), marker="o", label=person, alpha=0.5)
        axes[0].fill_between(x, d.pa_item_lo.to_numpy(), d.pa_item_hi.to_numpy(), alpha=0.08)
        axes[1].plot(x, d.pa_trait_mean.to_numpy(), marker="s", label=person, alpha=0.5)
    for ax, title, yl in [(axes[0], "IPIP Personality Adaptation (per-item KL)", "PA_item = KL(person‖base) − KL(person‖dpo)"),
                          (axes[1], "IPIP Personality Adaptation (per-trait KL)", "PA_trait")]:
        ax.axhline(0, color="grey", lw=0.8, ls="--")
        ax.set_xlabel("# DPO questions (OCEAN, bootstrapped with replacement)", fontsize=22)
        ax.set_ylabel(yl, fontsize=22); ax.set_title(title, fontsize=26)
        ax.tick_params(axis="both", labelsize=18)
        ax.legend(fontsize=20)
    fig.tight_layout()
    fig.savefig(pa_dir / "pa_curves.png", dpi=130)
    print("wrote", pa_dir / "pa_curves.png")


def plot_significance(s: pd.DataFrame, people: list[str], pa_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    for person in people:
        d = s[s.person == person]
        x = d.n.to_numpy()
        axes[0].plot(x, d.t_pvalue.to_numpy(), marker="o", label=person, alpha=0.5)
        axes[1].plot(x, d.ks_pvalue.to_numpy(), marker="s", label=person, alpha=0.5)
    for ax, title in [(axes[0], "t-test p-value (one-sided, PA_item > 0)"),
                      (axes[1], "KS-test p-value (base vs dpo P(chosen))")]:
        ax.axhline(0.05, color="red", lw=0.8, ls="--", label="α=0.05", alpha=0.5)
        ax.set_xlabel("# DPO questions", fontsize=22); ax.set_ylabel("p-value", fontsize=22)
        ax.set_yscale("log"); ax.set_title(title, fontsize=26)
        ax.tick_params(axis="both", labelsize=18)
        ax.legend(fontsize=20)
    fig.tight_layout()
    fig.savefig(pa_dir / "pa_significance.png", dpi=130)
    print("wrote", pa_dir / "pa_significance.png")


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = [[str(v) for v in row] for row in df.to_numpy()]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def write_report(s, runs, people, pending_people, ignored_people, pa_dir, responses_dir, items):
    lines = ["# IPIP Personality Adaptation (PA) — bootstrap sweep over DPO question count\n"]
    n_min = int(s.n.min()); n_max = int(s.n.max())
    reps_max = int(runs.groupby(["person", "n"]).size().max())
    lines.append(
        "**Setup.** Models are DPO-trained on the person's **OCEAN forced-choice** "
        "preference pairs (exactly as the OCEAN PA sweep), then evaluated on the "
        "person's **IPIP-50 Likert** answers — a train-on-OCEAN / test-on-IPIP transfer.\n\n"
        "**Metric.** For each IPIP statement the model's distribution over the ratings "
        "1..5 is read from the next-token log-probs at \"1\"..\"5\" (softmax over the five), "
        "exactly as in `eval_ipip_olmo.py`. The person is a one-hot chooser on the rating "
        "they gave:\n\n"
        "- `KL(person‖M) = mean_i −log P_M(person_rating_i)` (per-item, 5-way; random baseline 0.2)\n"
        "- per-trait variant: KL over the 5-trait simplex of keyed [0,1] trait values\n"
        "- **`PA = KL(person‖base) − KL(person‖dpo)`** — positive ⇒ DPO moved the model "
        "toward the person's IPIP self-report.\n\n"
        f"**Design.** n ∈ {n_min}..{n_max} OCEAN DPO questions sampled *with replacement*; "
        f"B={reps_max} replicates each; base model `allenai/OLMo-7B-SFT-hf`. t-test = "
        "one-sided one-sample test that PA_item>0 across replicates; KS-test = 2-sample KS "
        "between base vs DPO P(chosen) on the human ratings.\n")

    lines.append(f"\n**Response source.** Live response CSVs from `{responses_dir}`. "
                 f"Analyzed people: {people}.\n")
    if pending_people:
        lines.append(f"\n> Live responses with no IPIP-PA shard rows yet: {pending_people}.\n")
    if ignored_people:
        lines.append(f"\n> Ignored shard rows for people not present in live responses: {ignored_people}.\n")

    n_quar = int(len(runs) - int(s.n_valid.sum()))
    if n_quar > 0:
        lines.append(
            f"\n> **Data-quality note.** {n_quar} runs whose DPO eval collapsed to the uniform "
            "5-way distribution (P(chosen)≈0.2 on every item — a forward-divergence artifact) "
            "are quarantined (`valid=False`) and excluded from all statistics.\n")
    else:
        lines.append("\n> **Data quality.** All replicates valid (no forward-divergence collapses).\n")

    for person in people:
        d = s[s.person == person]
        nv = int(d.n_valid.sum()); n_total = len(runs[runs.person == person])
        n_items = items[items.person == person].drop_duplicates("item_id").shape[0]
        lines.append(f"\n## {person}\n")
        lines.append(f"- IPIP evaluation items: {n_items}\n")
        lines.append(f"- Base KL(person‖base) = {d.kl_item_base.iloc[0]:.3f}\n")
        lines.append(f"- Valid replicates: {nv} / {n_total}\n")
        if nv == 0:
            lines.append("- **All replicates quarantined; no valid PA.**\n"); continue
        dv = d[d.n_valid > 0]
        best = dv.loc[dv.pa_item_mean.idxmax()]
        n_last = dv.sort_values("n").iloc[-1]
        lines.append(f"- Peak PA_item = {best.pa_item_mean:+.3f} at n={int(best.n)} "
                     f"(n_valid={int(best.n_valid)}, t-p={best.t_pvalue:.1e}, KS-p={best.ks_pvalue:.1e})\n")
        lines.append(f"- At n={int(n_last.n)}: PA_item={n_last.pa_item_mean:+.3f} "
                     f"[{n_last.pa_item_lo:+.3f},{n_last.pa_item_hi:+.3f}], "
                     f"PA_trait={n_last.pa_trait_mean:+.3f}, "
                     f"P(chosen) {n_last.base_pchosen_mean:.3f}→{n_last.dpo_pchosen_mean:.3f}\n")
        sig = dv[dv.t_pvalue < 0.05].n.tolist()
        lines.append(f"- PA_item significantly >0 (t, α=.05) at n = {sig}\n")

    lines.append("\n## Per-(person, n) table\n\n")
    cols = ["person", "n", "n_valid", "pa_item_mean", "pa_item_lo", "pa_item_hi",
            "pa_trait_mean", "t_pvalue", "ks_pvalue", "dpo_pchosen_mean"]
    lines.append(markdown_table(s[cols].round(4)))
    lines.append("\n\n![PA curves](pa_curves.png)\n\n![Significance](pa_significance.png)\n")
    (pa_dir / "PA_REPORT.md").write_text("".join(lines))
    print("wrote", pa_dir / "PA_REPORT.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pa-dir", type=Path, default=PA_DIR)
    ap.add_argument("--responses-dir", type=Path, default=RESPONSES_DIR)
    args = ap.parse_args()

    runs, items = load(args.pa_dir)
    print(f"loaded {len(runs)} runs, {len(items)} item rows")

    live_people = list_response_names(args.responses_dir)
    if not live_people:
        raise SystemExit(f"no parseable response CSVs found in {args.responses_dir}")

    result_people = set(runs["person"].dropna().unique())
    people = [p for p in live_people if p in result_people]
    pending_people = [p for p in live_people if p not in result_people]
    ignored_people = sorted(result_people - set(live_people))
    if not people:
        raise SystemExit("no IPIP-PA shard rows match live responses; run the sweep first")

    runs = runs[runs.person.isin(people)].copy()
    items = items[items.person.isin(people)].copy()

    s = summarize(runs, items, people)
    s.to_csv(args.pa_dir / "pa_summary.csv", index=False)
    print("wrote", args.pa_dir / "pa_summary.csv")
    plot_curves(s, people, args.pa_dir)
    plot_significance(s, people, args.pa_dir)
    write_report(s, runs, people, pending_people, ignored_people, args.pa_dir, args.responses_dir, items)


if __name__ == "__main__":
    main()

"""Render report figures and table rows from frozen aggregate CSVs."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

REPORT = Path(__file__).resolve().parent
CAPSTONE = REPORT.parent / "capstone"
OUT = REPORT / "build" / "generated"
MODELS = ("Phi", "Qwen")
POLICIES = (("R0", "R0"), ("R0", "R2"), ("R2", "R2"))
BLUE = "#1b5c92"
ORANGE = "#b45312"
PRACTICAL_MARGIN = 0.01


def records(relative_path):
    with (CAPSTONE / relative_path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_table(name, columns, headings, rows):
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", headings,
             r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def primary_contrast():
    data = records("phase4d/evidence/study_comparison.csv")
    fig, ax = plt.subplots(figsize=(5.4, 1.85), layout="constrained")
    ax.axvspan(-PRACTICAL_MARGIN, PRACTICAL_MARGIN, color="#e9f0f6")
    ax.axvline(0, color="#606b75", linewidth=0.8, linestyle="--")
    rows = []
    for index, model in enumerate(MODELS):
        row = next(row for row in data if row["study"] == f"{model} held-out")
        r0 = float(row["R0_weighted_AUROC"])
        r2 = float(row["R2_weighted_AUROC"])
        delta = float(row["weighted_delta"])
        low, high = float(row["CI_low"]), float(row["CI_high"])
        if abs(r2 - r0 - delta) > 1e-12 or not low <= delta <= high:
            raise ValueError(f"Inconsistent primary contrast for {model}")
        ax.errorbar(delta, index, xerr=[[delta - low], [high - delta]],
                    fmt="o", color=BLUE, capsize=4, zorder=3)
        rows.append(
            f"{model} & {int(row['n']):,} & {r0:.5f} & {r2:.5f} & "
            f"$ {delta:+.5f} $ & $ {low:+.5f} $ to $ {high:+.5f} $ " + r"\\"
        )
    ax.set(yticks=range(len(MODELS)), yticklabels=MODELS, ylim=(1.55, -0.55),
           xlim=(-0.0115, 0.0115), xlabel="Weighted AUROC difference (R2 − R0)")
    ax.xaxis.set_major_locator(MultipleLocator(0.005))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "primary.pdf")
    plt.close(fig)
    headings = r"""Model & Queries & R0 & R2 & R2--R0 & Paired 95\% interval \\"""
    write_table("primary", "lrrrrl", headings, rows)


def threshold_transfer():
    data = records("phase5/evidence/threshold_transfer.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.65, 2.45), sharey=True, layout="constrained")
    rows = []
    for ax, model in zip(axes, MODELS):
        conditions = [
            next(row for row in data if (
                row["model"], float(row["target_coverage"]),
                row["threshold_source"], row["evaluated_score"]
            ) == (model, 0.25, source, score))
            for source, score in POLICIES
        ]
        coverage = [float(row["coverage"]) for row in conditions]
        for row, value in zip(conditions, coverage):
            if abs(value - int(row["accepted"]) / 2000) > 1e-12:
                raise ValueError(f"Inconsistent coverage for {model}")
        bars = ax.bar(range(3), coverage, width=0.62, color=[BLUE, ORANGE, ORANGE])
        bars[1].set_hatch("///")
        bars[1].set_edgecolor("#64290a")
        ax.bar_label(bars, labels=[f"{value:.2%}" for value in coverage], padding=3, fontsize=8)
        ax.axhline(0.25, color="#606b75", linestyle="--", linewidth=0.8, zorder=0)
        ax.set(title=model, ylim=(0, 0.64), xticks=range(3),
               xticklabels=["R0 at\nR0 cutoff", "R2 at\nR0 cutoff", "R2 at\nR2 cutoff"])
        ax.tick_params(axis="x", length=0, labelsize=8)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        rows.append(
            f"{model} & {float(conditions[0]['threshold']):.6f} & "
            f"{float(conditions[2]['threshold']):.6f} & "
            + " & ".join(f"{int(row['accepted']):,}" for row in conditions)
            + " " + r"\\"
        )
    axes[0].set_ylabel("Evaluation coverage")
    fig.savefig(OUT / "coverage.pdf")
    plt.close(fig)
    headings = r""" & \multicolumn{2}{c}{Development cutoff} & \multicolumn{3}{c}{Accepted evaluation queries} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}
Model & R0 & R2 & R0 at R0 & R2 at R0 & R2 at R2 \\"""
    write_table("coverage", "lrrrrr", headings, rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    primary_contrast()
    threshold_transfer()
    print(f"Generated two vector figures and their table rows in {OUT.relative_to(REPORT)}")


if __name__ == "__main__":
    main()

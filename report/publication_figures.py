"""Render publication figures from Portfolio B's frozen aggregate tables."""
from pathlib import Path

from build_evidence import OUT, plt, records
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter

TEXT_WIDTH = 5.5  # inches, set by the official NeurIPS style
FIGURES = OUT / "publication"
MODELS = (("capture_phi", "Phi"), ("capture_qwen3", "Qwen-3B"))
INK = "#272727"
BLUE = "#20597f"
RUST = "#94441d"
BAND = "#e9e9e9"
MARGIN = 0.01
LEGEND = dict(loc="lower center", bbox_to_anchor=(0.5, 0), borderaxespad=0.25)


def evidence(table):
    return records(f"portfolio_b/evidence/{table}.csv")


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def interval(ax, row, fields, y, color, marker, *, scale=1, linestyle="-", hollow=False):
    """Draw a point and both saved endpoints, keeping the endpoints as coordinates."""
    value, low, high = (scale * float(row[key]) for key in fields)
    if not low <= value <= high:
        raise ValueError(f"{fields} values out of order: {low}, {value}, {high}")
    ax.plot([low, high], [y, y], color=color, linestyle=linestyle,
            marker="|", markersize=4, markeredgewidth=0.8)
    ax.plot(value, y, color=color, linestyle="none", marker=marker, markersize=4,
            markeredgewidth=0.85, markerfacecolor="white" if hollow else color, zorder=4)


def horizontal_axis(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")


def reference_zero(ax, horizontal=False):
    draw = ax.axhline if horizontal else ax.axvline
    draw(0, color="#666666", linewidth=0.75, linestyle=(0, (3, 2)))


def factorial():
    rows = [r for r in evidence("factorial_contrasts") if r["readout"] != "R2-R0"]
    lookup = {(r["cohort"], r["readout"], r["contrast"]): r for r in rows}
    order = [r for r in rows if r["contrast"] == "I-F"]
    group_rows = (
        ("Released cohorts", [r for r in order if r["readout"] == "Raw" and r["anomalous"] == "False"]),
        ("Anomalous release", [r for r in order if r["anomalous"] == "True"]),
        ("Capstone captures", [r for r in order if r["readout"] != "Raw"]),
    )

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.45), sharey=True)
    fig.subplots_adjust(left=0.263, right=0.967, top=0.923, bottom=0.126, wspace=0.23)
    panels = (
        ("I-F", "(a) Layer increment", (-0.030, 0.048), (-0.02, 0, 0.02, 0.04)),
        ("F-P", "(b) Token increment", (-0.033, 0.164), (0, 0.05, 0.10, 0.15)),
    )
    for ax, (contrast, title, limits, ticks) in zip(axes, panels):
        horizontal_axis(ax)
        ax.axvspan(-MARGIN, MARGIN, color=BAND, zorder=0)
        reference_zero(ax)
        y = 0
        for group, members in group_rows:
            if ax is axes[0]:
                ax.text(-0.74, y, group, transform=ax.get_yaxis_transform(),
                        va="center", weight="bold", size=8.5)
            y += 0.95
            for key in members:
                readout = key["readout"]
                anomalous = key["anomalous"] == "True"
                label = key["label"].replace(" · ", " / ")
                if readout != "Raw":
                    label = f"{label} {readout}"
                if anomalous:
                    label = f"{label} ({key['n']})"
                if ax is axes[0]:
                    ax.text(-0.70, y, label, transform=ax.get_yaxis_transform(),
                            va="center", size=8.5)
                color = RUST if anomalous else INK if readout == "Raw" else BLUE
                marker = "D" if anomalous else "o" if readout == "Raw" else "s"
                row = lookup[key["cohort"], readout, contrast]
                interval(ax, row, ("point", "ci_low", "ci_high"), y,
                         color, marker, hollow=readout == "R0")
                y += 1
            y += 0.30
        ax.set(yticks=[], ylim=(y - 0.73, -0.5), title=title)
        ax.set_xticks(ticks)
        ax.set_xlim(limits)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axes[0].set_xlabel(r"$\Delta$ AUROC ($I-F$)")
    axes[1].set_xlabel(r"$\Delta$ AUROC ($F-P$)")
    save(fig, "factorial")


def pair_movement():
    rows = {(r["cohort"], r["comparison"]): r for r in evidence("pair_movement")}
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 1.93), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.254, right=0.973, top=0.86, bottom=0.34, wspace=0.19)
    loss_fill = "#f4d0b6"
    gain_fill = "#82a9c5"
    for ax, (panel, (cohort, model)) in zip(axes, zip(("a", "b"), MODELS)):
        horizontal_axis(ax)
        reference_zero(ax)
        for y, score in enumerate(("I", "J", "F")):
            row = rows[cohort, score]
            loss = -100 * float(row["loss"])
            gain = 100 * float(row["gain"])
            ax.barh(y, loss, height=0.49, color=loss_fill, edgecolor=RUST, linewidth=0.5, hatch="///")
            ax.barh(y, gain, height=0.49, color=gain_fill, edgecolor=BLUE, linewidth=0.5)
            for low, high in [
                (-100 * float(row["loss_ci_high"]), -100 * float(row["loss_ci_low"])),
                (100 * float(row["gain_ci_low"]), 100 * float(row["gain_ci_high"])),
            ]:
                ax.plot([low, high], [y, y], color=INK, marker="|",
                        markersize=4, markeredgewidth=0.8)
            ax.plot(100 * float(row["net"]), y, linestyle="none", marker="D", color=INK,
                    markerfacecolor="white", markersize=4, markeredgewidth=0.85)
        ax.set_title(f"({panel}) {model}")
        ax.set(xticks=(-10, -5, 0, 5, 10), xlim=(-12.8, 11.6), ylim=(2.49, -0.49))
    axes[0].set_yticks(range(3), ["Full IC ($I$)", "Intermediate ($J$)", "Final row ($F$)"])
    fig.supxlabel("Change in pair credit (pp)", x=0.613, y=0.145)
    fig.legend(handles=[
        Patch(facecolor=loss_fill, edgecolor=RUST, hatch="///", label="Loss"),
        Patch(facecolor=gain_fill, edgecolor=BLUE, label="Gain"),
        Line2D([], [], linestyle="none", marker="D", color=INK, markerfacecolor="white",
               markersize=4, label="Net"),
    ], ncols=3, **LEGEND)
    save(fig, "pair_movement")


def label_sensitivity():
    rows = [r for r in evidence("label_sensitivity")
            if r["comparison"] == "I2-I0" and r["prevalence_mode"] == "variable" and int(r["budget"]) <= 100]
    regimes = (
        ("unrestricted", "Any query", BLUE, "-"),
        ("evaluator_disagreement", "Evaluator disagreements", RUST, "--"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.16), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.138, right=0.964, top=0.873, bottom=0.31, wspace=0.14)
    for ax, (panel, (cohort, model)) in zip(axes, zip(("a", "b"), MODELS)):
        ax.grid(axis="y")
        ax.axhspan(-MARGIN, MARGIN, color=BAND, zorder=0)
        reference_zero(ax, horizontal=True)
        for regime, title, color, linestyle in regimes:
            series = sorted((r for r in rows if r["cohort"] == cohort and r["eligibility"] == regime),
                            key=lambda r: int(r["budget"]))
            budget = [int(r["budget"]) for r in series]
            if budget != list(range(101)):
                raise ValueError(f"Missing or duplicated label budgets for {cohort}, {regime}")
            low, high = ([float(r[key]) for r in series] for key in ("min", "max"))
            ax.fill_between(budget, low, high, color=color, alpha=0.075, step="post")
            ax.step(budget, low, where="post", color=color, linestyle=linestyle)
            ax.step(budget, high, where="post", color=color, linestyle=linestyle, label=title)
        ax.set_title(f"({panel}) {model}")
        ax.set(xticks=(0, 25, 50, 75, 100), xlim=(0, 100))
    axes[0].set(yticks=(-0.04, -0.02, 0, 0.02, 0.04), ylim=(-0.043, 0.047),
                ylabel=r"R2 $-$ R0 AUROC")
    fig.supxlabel("Maximum label flips", x=0.551, y=0.135)
    fig.legend(handles=axes[0].get_legend_handles_labels()[0], ncols=2, **LEGEND)
    save(fig, "label_sensitivity")


def thresholds():
    rows = {(r["cohort"], r["uncertainty_regime"]): r for r in evidence("threshold_uncertainty")
            if float(r["target"]) == 0.25 and r["policy_or_contrast"] == "transfer_minus_baseline"
            and r["estimand"] == "coverage_change"}
    regimes = (
        ("fixed_cutoffs", "Fixed cutoff", INK, "s", "-", -0.15),
        ("estimated_cutoffs", "Re-estimated cutoff", BLUE, "o", "--", 0.15),
    )
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 1.57))
    fig.subplots_adjust(left=0.138, right=0.972, top=0.942, bottom=0.39)
    horizontal_axis(ax)
    reference_zero(ax)
    for y, (cohort, _) in enumerate(MODELS):
        for regime, _, color, marker, linestyle, offset in regimes:
            interval(ax, rows[cohort, regime], ("observed", "ci_low", "ci_high"), y + offset,
                     color, marker, scale=100, linestyle=linestyle, hollow=marker == "o")
    ax.set(yticks=range(2), yticklabels=[name for _, name in MODELS], ylim=(1.49, -0.49),
           xticks=range(0, 36, 5), xlim=(-0.6, 36), xlabel="Evaluation coverage increase (pp)")
    fig.legend(handles=[
        Line2D([], [], label=title, color=color, linestyle=linestyle, marker=marker, markersize=4,
               markerfacecolor="white" if marker == "o" else color)
        for _, title, color, marker, linestyle, _ in regimes
    ], ncols=2, **LEGEND)
    save(fig, "threshold_uncertainty")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    with plt.style.context(Path(__file__).with_name("publication.mplstyle")):
        factorial()
        pair_movement()
        label_sensitivity()
        thresholds()


if __name__ == "__main__":
    main()

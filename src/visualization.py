"""Visualization functions for signal plotting."""

from config.paths import path_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def plot_signals_with_gradients(
    time, signal1, signal2, grad_points1, grad_points2, labels
):
    """Plot two signals with gradient lines."""
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot first signal
    ax1.plot(time, signal1, color="tab:blue", lw=2.5, label=labels[0])
    ax1.plot(
        [grad_points1[1], grad_points1[2]],
        [grad_points1[3], grad_points1[4]],
        color="black",
        ls="--",
        lw=3,
        alpha=0.7,
        label=f"{labels[0]} gradient",
    )
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel(labels[0])
    ax1.set_ylim(bottom=0)

    # Plot second signal on twin axis
    ax2 = ax1.twinx()
    ax2.plot(time, signal2, color="tab:red", ls="--", lw=2, label=labels[1])
    ax2.plot(
        [grad_points2[1], grad_points2[2]],
        [grad_points2[3], grad_points2[4]],
        color="black",
        ls=":",
        lw=3,
        alpha=0.7,
        label=f"{labels[1]} gradient",
    )
    ax2.set_ylabel(labels[1])
    ax2.set_ylim(bottom=0)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.tight_layout()
    return fig


def keep_iqr(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return s.between(q1 - k * iqr, q3 + k * iqr)


def create_comparison_plot(
    df, metric="zva", group_by="Sex", title_metric="VAL", apply_iqr_filter=True
):
    """
    Create comparison plot showing individual trajectories and change distributions.

    Args:
        metric (str): Column name for the metric to plot (e.g., "zva", "Zva_TD", "SVR")
        group_by (str): Column name for grouping (e.g., "Sex", "flow_grade")
        title_metric (str): Display name for the metric in plot titles
        apply_iqr_filter (bool): Whether to apply IQR filtering to remove outliers
    """

    # Create pivot table for metric data
    metric_pivot = df.pivot(
        index="Study Number", columns="Status", values=metric
    ).reset_index()

    # For flow_grade grouping, ensure we only use baseline flow grade
    if group_by == "flow_grade":
        # Get baseline flow grade for each participant
        baseline_flow_grade = df[df["Status"] == "Baseline"][
            ["pt_num", "flow_grade"]
        ].drop_duplicates("pt_num")
        metric_pivot = metric_pivot.merge(baseline_flow_grade, on="pt_num", how="left")
    else:
        # For other groupings (like Sex), merge as before
        metric_pivot = metric_pivot.merge(
            df[["pt_num", group_by]].drop_duplicates(), on="pt_num", how="left"
        )

    # Clean up group column
    metric_pivot[group_by] = metric_pivot[group_by].str.strip().str.lower()

    # Calculate change
    metric_pivot[f"{metric}_change"] = metric_pivot["Day 1"] - metric_pivot["Baseline"]

    # Apply IQR filtering if requested
    if apply_iqr_filter:
        mask = keep_iqr(metric_pivot["Baseline"]) & keep_iqr(metric_pivot["Day 1"])
        data = metric_pivot.loc[mask].reset_index(drop=True)
        # print(f"IQR filtering applied: {len(metric_pivot)} → {len(data)} participants")
    else:
        data = metric_pivot
        # print(f"No IQR filtering: {len(data)} participants")

    # Set up plotting
    palette = {
        "f": "tab:red",
        "m": "tab:blue",
        "hf": "tab:red",
        "lf": "tab:blue",
    }
    group_order = sorted(data[group_by].unique())

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{title_metric} Comparison by {group_by.capitalize()}", fontsize=16)

    # Left panel: Individual trajectories
    x_pos = [0, 1]
    for group in group_order:
        colour = palette.get(group, "grey")
        g = data[data[group_by] == group]

        # Plot individual trajectories
        for _, r in g.iterrows():
            axs[0].plot(
                x_pos,
                [r["Baseline"], r["Day 1"]],
                marker="o",
                lw=1,
                alpha=0.35,
                color=colour,
            )

        # Plot group means
        axs[0].plot(
            x_pos,
            [g["Baseline"].mean(), g["Day 1"].mean()],
            lw=4,
            marker="o",
            markersize=7,
            color=colour,
            label=f"{group}",
        )

    axs[0].set_xticks(x_pos)
    axs[0].set_xticklabels(["Baseline", "Day 1 post TAVI"])
    axs[0].set_ylabel(title_metric)
    axs[0].set_xlim(-0.15, 1.15)
    axs[0].margins(y=0.1)
    axs[0].legend(loc="upper right")

    groups_clean = []
    for group in group_order:
        raw = data.loc[data[group_by] == group, f"{metric}_change"]
        if apply_iqr_filter:
            clean = raw[keep_iqr(raw)]
        else:
            clean = raw.dropna()
        groups_clean.append(clean)

    axs[1].boxplot(groups_clean, tick_labels=group_order, widths=0.5, showfliers=False)

    for i, (group, clean) in enumerate(zip(group_order, groups_clean), start=1):
        print(f"{group}: n={len(clean)}")
        jitter = (np.random.randn(len(clean)) * 0.05) + i
        axs[1].scatter(jitter, clean, alpha=0.6, color=palette.get(group, "grey"))

    axs[1].set_ylabel(f"Δ{title_metric}")

    plt.tight_layout()

    if len(groups_clean) == 2:
        tval, pval = stats.ttest_ind(*groups_clean, equal_var=False)
        print(f"Welch t-test: t = {tval:.3f}, p = {pval:.4f}")

    return fig

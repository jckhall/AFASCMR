from config.paths import path_manager
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.metadata import get_params
from src.processing import process_timepoint

participant_id = "AFAS30"

DEFAULT_PARAMS = {
    "CT_1_T1": 103.3,  # ms
    "CT_1_T2": 98.3,  # ms
    "PG_T1": 56,  # mmHg
    "PG_T2": 18,  # mmHg
}

# Column name constants
TIME_T1_COL = "TIME_AA_FLOW_T1"
FLOW_T1_COL = "AA_FLOW_T1"
PRESSURE_T1_COL = "PRESSURE_T1"
TIME_T2_COL = "TIME_AA_FLOW_T2"
FLOW_T2_COL = "AA_FLOW_T2"
PRESSURE_T2_COL = "PRESSURE_T2"

if __name__ == "__main__":
    # Load data and parameters
    params = get_params(participant_id, DEFAULT_PARAMS)
    print(params)
    waveform_path = path_manager.participant_data_dir / participant_id / "waveforms.csv"
    df = pd.read_csv(waveform_path)

    # Process both timepoints
    baseline = process_timepoint(
        df,
        TIME_T1_COL,
        FLOW_T1_COL,
        PRESSURE_T1_COL,
        params["CT_1_T1"],
        percent_to_peak=0.95,
    )
    post = process_timepoint(
        df,
        TIME_T2_COL,
        FLOW_T2_COL,
        PRESSURE_T2_COL,
        params["CT_1_T2"],
        percent_to_peak=0.95,
    )

    print(f"Baseline Flow gradient: {baseline['flow_grad']:.2f}")
    print(f"Baseline Pressure gradient: {baseline['pressure_grad']:.2f}")
    print(f"Post Flow gradient: {post['flow_grad']:.2f}")
    print(f"Post Pressure gradient: {post['pressure_grad']:.2f}")

    ZVA_INS_T1 = (
        (baseline["pressure_grad"] + params["PG_T1"]) / baseline["flow_grad"]
    ) * 1333.32
    ZVA_INS_T2 = (
        (post["pressure_grad"] + params["PG_T2"]) / post["flow_grad"]
    ) * 1333.32

    print(f"Baseline ZVA_INS: {ZVA_INS_T1:.2f}")
    print(f"Post ZVA_INS: {ZVA_INS_T2:.2f}")
    print(f"Change: {ZVA_INS_T2 - ZVA_INS_T1:.2f}")

    # Save ZVA_INS results to patient folder
    results = {
        "FLOW_GRAD_T1": baseline["flow_grad"],
        "FLOW_GRAD_T2": post["flow_grad"],
        "PRESSURE_GRAD_T1": baseline["pressure_grad"],
        "PRESSURE_GRAD_T2": post["pressure_grad"],
        "ZVA_INS_T1": ZVA_INS_T1,
        "ZVA_INS_T2": ZVA_INS_T2,
        "ZVA_INS_CHANGE": ZVA_INS_T2 - ZVA_INS_T1,
    }

    results_df = pd.DataFrame([results])
    output_path = (
        path_manager.participant_data_dir / participant_id / "ZVA_INS_results.csv"
    )
    results_df.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")

    # Create plot matching reference chart style
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Flow curves (left axis)
    ax1.plot(
        baseline["time_ms"],
        baseline["flow"],
        color="tab:red",
        linestyle="-",
        lw=2,
        label="Baseline AA flow",
    )
    ax1.plot(
        post["time_ms"],
        post["flow"],
        color="tab:blue",
        linestyle="-",
        lw=2,
        label="flow post TAVI",
    )
    ax1.plot(
        baseline["grad_times_ms"],
        baseline["grad_flow_vals"],
        "k--",
        lw=2,
        alpha=1.0,
        label="baseline flow gradient",
    )
    ax1.plot(
        post["grad_times_ms"],
        post["grad_flow_vals"],
        "k--",
        lw=2,
        alpha=1.0,
        label="post flow gradient",
    )
    ax1.set_xlabel("time (msec)")
    ax1.set_ylabel("Flow (mL/s)", color="k")
    # ax1.set_ylim(bottom=-10, top=400)

    # Pressure curves (right axis)
    ax2 = ax1.twinx()
    ax2.plot(
        baseline["time_ms"],
        baseline["pressure"],
        color="tab:red",
        linestyle="--",
        lw=2,
        label="Aortic pressure",
    )
    ax2.plot(
        post["time_ms"],
        post["pressure"],
        color="tab:blue",
        linestyle="--",
        lw=2,
        label="pressure post TAVI",
    )
    ax2.plot(
        baseline["grad_times_ms"],
        baseline["grad_pressure_vals"],
        "k--",
        lw=2,
        alpha=1.0,
        label="baseline pressure gradient",
    )
    ax2.plot(
        post["grad_times_ms"],
        post["grad_pressure_vals"],
        "k--",
        lw=2,
        alpha=1.0,
        label="post pressure gradient",
    )
    ax2.set_ylabel("Pressure (mmHg)", color="k")
    ax2.set_ylim(bottom=0)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.tight_layout()
    plt.show()

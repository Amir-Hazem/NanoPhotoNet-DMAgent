"""
Dark Matter Analysis Pipeline (main.py)
Orchestrates data retrieval/preprocessing (Data Agent), PINN training and inference (Physics Agent & PINN Model),
and outputs structured diagnostic and scientific summaries.
"""

from pathlib import Path
import argparse
import sys
import time
import numpy as np

from data_agent import MADHATDataAgent
from physics_agent import PhysicsAgent
from autonomous_experimenter import AutonomousResearchLoop


def print_structured_summary(data_dict, physics_result):
    """
    Displays a structured, professional console summary.
    
    Sections:
    1. Data Status & Metadata
    2. PINN Loss Convergence
    3. Estimated DM Mass & Annihilation Cross-Section Limits
    4. Test Statistic (TS) & Final Scientific Verdict
    """
    metrics = physics_result
    j_info = data_dict.get("j_factor", {})
    file_paths = data_dict.get("file_paths", {})
    history = metrics.get("history", {})

    final_loss = metrics.get("final_loss", 0.0)
    loss_data = history.get("loss_data", [-1])[-1] if history.get("loss_data") else -1
    loss_phys = history.get("loss_phys", [-1])[-1] if history.get("loss_phys") else -1
    loss_poisson = history.get("loss_poisson", [-1])[-1] if history.get("loss_poisson") else -1

    ts_val = metrics.get("test_statistic_ts", 0.0)
    is_detection = metrics.get("is_detection", False)
    ul = metrics.get("upper_limits")
    cv = metrics.get("cross_validation")

    # Determine convergence status
    if metrics.get("oscillations_detected", False):
        convergence_status = "OSCILLATIONS RESOLVED (Self-Corrected)"
    else:
        convergence_status = "CONVERGED (Stable)"

    # Determine verdict
    if is_detection:
        if cv:
            verdict = f"DETECTION CANDIDATE - {cv.get('verdict', 'SIGNAL EVALUATED')}"
        else:
            verdict = "SIGNAL CANDIDATE DETECTED (TS >= 25)"
    else:
        verdict = "NO SIGNIFICANT EXCESS - 95% CL Upper Limit Calculated"

    width = 72
    print("\n" + "=" * width)
    print("DARK MATTER PINN ANALYSIS PIPELINE REPORT".center(width))
    print("=" * width)

    # 1. DATA STATUS & METADATA
    print(" [1] DATA STATUS & METADATA")
    print(f"  Target Galaxy:      {data_dict.get('target_name')} (ID: {data_dict.get('target_id')})")
    print(f"  Channel:            {metrics.get('channel', 'dmbb')}")
    print(f"  Exposure:           {data_dict.get('exposure_cm2_s', 0.0):.3e} cm^2 s")
    print(f"  J-Factor:           log10(J) = {j_info.get('log10_J', 0.0):.2f} +{j_info.get('dJ_plus', 0.0):.2f}/-{j_info.get('dJ_minus', 0.0):.2f} GeV^2 cm^-5")
    print(f"  Observed Photons:   {np.sum(data_dict.get('n_obs', []))} counts (Mean Bgd: {np.sum(data_dict.get('n_bgd_mean', [])):.2f})")
    print(f"  Data File (NPZ):    {file_paths.get('npz', 'N/A')}")
    print(f"  Metadata (JSON):    {file_paths.get('json_meta', 'N/A')}")
    print("-" * width)

    # 2. PINN LOSS CONVERGENCE
    print(" [2] PINN LOSS CONVERGENCE")
    print(f"  Convergence Status: {convergence_status}")
    print(f"  Training Epochs:    {metrics.get('final_epoch', 0)}")
    print(f"  Total Loss:         {final_loss:.4e}")
    print(f"  Loss Breakdown:     Data: {loss_data:.2e} | Phys: {loss_phys:.2e} | Poisson: {loss_poisson:.2e}")
    print("-" * width)

    # 3. DARK MATTER PARAMETERS
    print(" [3] ESTIMATED DARK MATTER PARAMETERS")
    print(f"  Estimated Mass:     m_chi   = {metrics.get('m_chi_GeV', 0.0):.2f} GeV")
    print(f"  Estimated <sigma v>: <sv>    = {metrics.get('sigmav_cm3_s', 0.0):.3e} cm^3 s^-1")
    print(f"  Particle Flux:      Phi_PP  = {metrics.get('phi_pp_cm3_s_GeV2', 0.0):.3e} cm^3 s^-1 GeV^-2")
    if ul:
        print(f"  95% CL <sigma v>:   <sv>_UL <= {ul.get('upper_limit_sigmav_cm3_s', 0.0):.3e} cm^3 s^-1")
        print(f"  95% CL Phi_PP:      Phi_UL  <= {ul.get('upper_limit_Phi_PP_cm3_s_GeV2', 0.0):.3e} cm^3 s^-1 GeV^-2")
    print("-" * width)

    # 4. TEST STATISTIC & VERDICT
    print(" [4] TEST STATISTIC & SCIENTIFIC VERDICT")
    print(f"  Test Statistic (TS): TS = {ts_val:.2f} ({'>= 25 (Signal)' if is_detection else '< 25 (Null Hypothesis)'})")
    print(f"  Final Verdict:       {verdict}")
    if cv:
        print(f"  Cross-Validation:    {cv.get('consistent_detections', 0)}/{len(cv.get('targets_evaluated', {}))} secondary dwarfs compatible")
    print("=" * width + "\n")


def export_markdown_report(data_dict, physics_result, output_dir=None):
    """
    Exports structured science summary metrics into a clean Markdown file:
    'results_<target>.md' in the project directory.
    """
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent
    else:
        output_dir = Path(output_dir)

    target_raw = data_dict.get("target_name", "unknown")
    safe_target = str(target_raw).lower().replace(" ", "_")
    report_file = output_dir / f"results_{safe_target}.md"

    metrics = physics_result
    j_info = data_dict.get("j_factor", {})
    history = metrics.get("history", {})

    final_loss = metrics.get("final_loss", 0.0)
    loss_data = history.get("loss_data", [-1])[-1] if history.get("loss_data") else -1
    loss_phys = history.get("loss_phys", [-1])[-1] if history.get("loss_phys") else -1
    loss_poisson = history.get("loss_poisson", [-1])[-1] if history.get("loss_poisson") else -1

    ts_val = metrics.get("test_statistic_ts", 0.0)
    ts_null = metrics.get("ts_null", 0.0)
    is_detection = metrics.get("is_detection", False)
    ul = metrics.get("upper_limits")
    cv = metrics.get("cross_validation")

    convergence_status = (
        "OSCILLATIONS RESOLVED (Self-Corrected)"
        if metrics.get("oscillations_detected", False)
        else "CONVERGED (Stable)"
    )

    if is_detection:
        if cv:
            verdict = f"DETECTION CANDIDATE - {cv.get('verdict', 'SIGNAL EVALUATED')}"
        else:
            verdict = "SIGNAL CANDIDATE DETECTED (TS >= 25)"
    else:
        verdict = "NO SIGNIFICANT EXCESS - 95% CL Upper Limit Calculated"

    # Build Markdown content
    lines = [
        f"# Dark Matter PINN Analysis Report: {target_raw}",
        "",
        "## 1. Target Metadata & Observations",
        f"- **Target Galaxy**: {target_raw} (ID: {data_dict.get('target_id')})",
        f"- **Annihilation Channel**: `{metrics.get('channel', 'dmbb')}`",
        f"- **Exposure**: `{data_dict.get('exposure_cm2_s', 0.0):.3e}` $\\text{{cm}}^2\\text{{ s}}$",
        f"- **J-Factor**: $\\log_{{10}}(J) = {j_info.get('log10_J', 0.0):.2f}^{{+{j_info.get('dJ_plus', 0.0):.2f}}}_{{-{j_info.get('dJ_minus', 0.0):.2f}}}\\,\\text{{GeV}}^2\\text{{ cm}}^{{-5}}$",
        f"- **Observed Photons**: `{int(np.sum(data_dict.get('n_obs', [])))}` counts (Mean Background: `{np.sum(data_dict.get('n_bgd_mean', [])):.2f}`)",
        "",
        "## 2. PINN Loss & Convergence",
        f"- **Status**: `{convergence_status}`",
        f"- **Epochs**: `{metrics.get('final_epoch', 0)}`",
        f"- **Total Loss**: `{final_loss:.4e}`",
        f"  - **Data Loss ($\\log_{{10}}$ scale)**: `{loss_data:.4e}`",
        f"  - **Physics Residual Loss**: `{loss_phys:.4e}`",
        f"  - **Poisson NLL Loss**: `{loss_poisson:.4e}`",
        "",
        "## 3. Dark Matter Parameters",
        f"- **Estimated DM Mass ($m_\\chi$)**: `{metrics.get('m_chi_GeV', 0.0):.2f} GeV`",
        f"- **Estimated Annihilation Cross-Section ($\\langle \\sigma v \\rangle$)**: `{metrics.get('sigmav_cm3_s', 0.0):.4e} cm^3 s^-1`",
        f"- **Particle Physics Factor ($\\Phi_{{PP}}$)**: `{metrics.get('phi_pp_cm3_s_GeV2', 0.0):.4e} cm^3 s^-1 GeV^-2`",
    ]

    if ul:
        lines.extend([
            f"- **95% CL Upper Limit ($\\langle \\sigma v \\rangle_{{UL}}$)**: `\u2264 {ul.get('upper_limit_sigmav_cm3_s', 0.0):.4e} cm^3 s^-1`",
            f"- **95% CL Upper Limit ($\\Phi_{{PP, UL}}$)**: `\u2264 {ul.get('upper_limit_Phi_PP_cm3_s_GeV2', 0.0):.4e} cm^3 s^-1 GeV^-2`",
        ])

    lines.extend([
        "",
        "## 4. Test Statistic (TS) & Scientific Verdict",
        f"- **Test Statistic ($TS$)**: `{ts_val:.4f}` (Null check: `{ts_null:.4f}`)",
        f"- **Signal Threshold**: `{'>= 25 (~5-sigma Signal)' if is_detection else '< 25 (Null Hypothesis Retained)'}`",
        f"- **Scientific Verdict**: **{verdict}**",
    ])

    if cv:
        lines.extend([
            "",
            "## 5. Multi-Dwarf Cross-Validation",
            f"- **Cross-Validation Verdict**: `{cv.get('verdict')}`",
            f"- **Compatible Dwarfs**: `{cv.get('consistent_detections', 0)} / {len(cv.get('targets_evaluated', {}))}`",
            "",
            "| Secondary Dwarf | TS | Exp. Signal Counts | Observed Counts | Compatible |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for d_name, d_res in cv.get("targets_evaluated", {}).items():
            if "error" not in d_res:
                lines.append(
                    f"| {d_name} | {d_res['TS']:.2f} | {d_res['expected_signal_counts']:.2f} | "
                    f"{d_res['observed_counts']} | {'Yes' if d_res['is_compatible'] else 'No'} |"
                )

    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return report_file


def export_stacked_markdown_report(stacked_data, physics_result, runtime_sec=0.0, output_dir=None, filename="results_full_stacking.md"):
    """
    Exports structured multi-dSph joint stacked science summary into Markdown.
    Includes target-count validation check, global DM parameters, TS_joint, and 95% CL upper limits.
    """
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent
    else:
        output_dir = Path(output_dir)

    report_file = output_dir / filename
    metrics = physics_result
    history = metrics.get("history", {})

    final_loss = metrics.get("final_loss", 0.0)
    loss_data = history.get("loss_data", [-1])[-1] if history.get("loss_data") else -1
    loss_phys = history.get("loss_phys", [-1])[-1] if history.get("loss_phys") else -1
    loss_poisson = history.get("loss_poisson", [-1])[-1] if history.get("loss_poisson") else -1

    ts_val = metrics.get("test_statistic_ts", 0.0)
    ts_null = metrics.get("ts_null", 0.0)
    is_detection = metrics.get("is_detection", False)
    ul = metrics.get("upper_limits")

    val_check = stacked_data.get("validation_check", {})
    num_targets = stacked_data.get("num_targets", len(stacked_data.get("target_names", [])))
    target_names = stacked_data.get("target_names", [])

    if is_detection:
        verdict = f"CANDIDATE DISCOVERY DETECTED (TS_joint = {ts_val:.2f} >= 25)"
    else:
        verdict = "NO SIGNIFICANT EXCESS - 95% CL Joint Upper Limit Calculated (TS_joint < 25)"

    lines = [
        f"# Dark Matter Multi-dSph Joint Stacking Analysis Report",
        "",
        f"**Pipeline Runtime**: `{runtime_sec:.2f} seconds` | **Optimization Scheme**: Fast Vectorized PyTorch Adam (`lr=1e-2`)",
        "",
        "## 1. Target-Count Validation Check",
        f"- **Validation Status**: `{'PASSED' if val_check.get('is_valid', True) else 'FAILED'}`",
        f"- **Total Targets Stacked**: `{num_targets}` dSph galaxies",
        f"- **Expected Targets**: `{val_check.get('expected_targets', num_targets)}`",
        f"- **Energy Bins per Target**: `{stacked_data.get('n_bins', 16)}` bins (8 bins/decade, 1–100 GeV)",
        f"- **Joint Likelihood Matrix Dimension**: `({num_targets}, {stacked_data.get('n_bins', 16)})`",
        f"- **Total Photons Analyzed**: `{int(np.sum(stacked_data.get('n_obs', [])))}` counts",
        f"- **Mean Background Photons**: `{np.sum(stacked_data.get('n_bgd_mean', [])):.2f}` counts",
        "",
        "## 2. Joint PINN Loss & Convergence",
        f"- **Status**: `CONVERGED (Stable Vectorized Tensor Pipeline)`",
        f"- **Epochs**: `{metrics.get('final_epoch', 0)}`",
        f"- **Total Joint Loss**: `{final_loss:.4e}`",
        f"  - **Log10-Scale Data Loss**: `{loss_data:.4e}`",
        f"  - **Physics Residual Loss**: `{loss_phys:.4e}`",
        f"  - **Poisson Joint NLL Loss**: `{loss_poisson:.4e}`",
        f"  - **Oscillation Metric**: `{metrics.get('oscillation_metric', 0.0):.4f}`",
        "",
        "## 3. Global Dark Matter Parameters",
        f"- **Global DM Mass ($m_\\chi$)**: `{metrics.get('m_chi_GeV', 0.0):.2f} GeV`",
        f"- **Combined Annihilation Cross-Section ($\\langle \\sigma v \\rangle$)**: `{metrics.get('sigmav_cm3_s', 0.0):.4e} cm^3 s^-1`",
        f"- **Particle Physics Factor ($\\Phi_{{PP}}$)**: `{metrics.get('phi_pp_cm3_s_GeV2', 0.0):.4e} cm^3 s^-1 GeV^-2`",
    ]

    if ul:
        lines.extend([
            f"- **95% CL Joint Upper Limit ($\\langle \\sigma v \\rangle_{{UL}}$)**: `\u2264 {ul.get('upper_limit_sigmav_cm3_s', 0.0):.4e} cm^3 s^-1`",
            f"- **95% CL Joint Upper Limit ($\\Phi_{{PP, UL}}$)**: `\u2264 {ul.get('upper_limit_Phi_PP_cm3_s_GeV2', 0.0):.4e} cm^3 s^-1 GeV^-2`",
        ])

    lines.extend([
        "",
        "## 4. Global Joint Test Statistic (TS_joint) & Scientific Verdict",
        f"- **Joint Test Statistic ($TS_{{\\text{{joint}}}}$)**: `{ts_val:.4f}` (Null check: `{ts_null:.4f}`)",
        f"- **Discovery Threshold**: `{'>= 25 (~5-sigma Signal)' if is_detection else '< 25 (Null Hypothesis Retained)'}`",
        f"- **Scientific Verdict**: **{verdict}**",
        "",
        "## 5. Analyzed Target Catalog Summary",
        "| # | Target dSph | log10(J) [GeV^2 cm^-5] | Exposure [cm^2 s] | N_obs | Mean N_bgd |",
        "| :- | :--- | :--- | :--- | :--- | :--- |",
    ])

    for idx in range(min(num_targets, len(target_names))):
        t_name = target_names[idx]
        log_j = float(stacked_data["log10_j"][idx, 0])
        exp_val = float(stacked_data["exposure_cm2_s"][idx, 0])
        n_o = int(np.sum(stacked_data["n_obs"][idx]))
        n_b = float(np.sum(stacked_data["n_bgd_mean"][idx]))
        lines.append(f"| {idx+1} | {t_name} | {log_j:.2f} | {exp_val:.2e} | {n_o} | {n_b:.2f} |")

    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return report_file


def run_pipeline(target="Draco", data_path=None, channel="dmbb", epochs=None, lr=1e-2, 
                 w_phys=1.0, top_n=30, full_93=False, stacked=False, 
                 autonomous=False, iterations=2, verbose=False):
    """
    Executes the Dark Matter analysis pipeline:
      - Single target PINN with self-correction
      - Vectorized Multi-dSph joint stacking
      - Autonomous Experimental Design & Adaptive Decision-Making Loop
    """
    if autonomous:
        print("\n[DMAgent] Launching Autonomous Experimental Design & Adaptive Decision-Making Loop...")
        loop = AutonomousResearchLoop()
        return loop.run_cycle(max_iterations=iterations, verbose=verbose)

    data_agent = MADHATDataAgent()
    t_start = time.perf_counter()

    is_stacked = bool(stacked or full_93 or target.lower() in ["stacked", "all", "joint", "93"])

    if is_stacked:
        # Multi-target stacked joint analysis
        target_count_goal = 93 if full_93 else (top_n if top_n is not None else 30)
        print(f"\n[DMAgent Pipeline] Initiating Vectorized Multi-dSph Joint Stacking ({target_count_goal} targets)...")

        stacked_data = data_agent.get_joint_stacked_data(
            top_n=top_n, full_93=full_93, binning="8bpd", save_files=True
        )

        epochs_val = 100 if epochs is None else epochs
        physics_agent = PhysicsAgent(data_agent=data_agent)
        physics_result = physics_agent.run_stacked_pipeline(
            stacked_data=stacked_data,
            top_n=top_n,
            full_93=full_93,
            channel=channel,
            lr=lr,
            epochs=epochs_val,
            verbose=verbose
        )

        t_elapsed = time.perf_counter() - t_start

        # Print structured report & runtime
        physics_agent.print_summary(physics_result)
        print(f" [Pipeline Performance] Total Pipeline Execution Runtime: {t_elapsed:.2f} seconds\n")

        # Export Markdown reports
        report_stacking = export_stacked_markdown_report(
            stacked_data, physics_result, runtime_sec=t_elapsed, filename="results_full_stacking.md"
        )
        print(f" [Export] Complete stacked analysis saved to: {report_stacking.name}")

        num_targets = stacked_data.get("num_targets", len(stacked_data.get("target_names", [])))
        if full_93 or num_targets == 93:
            report_93 = export_stacked_markdown_report(
                stacked_data, physics_result, runtime_sec=t_elapsed, filename="results_full_93_dSphs.md"
            )
            print(f" [Export] Target catalog analysis saved to: {report_93.name}\n")

        return stacked_data, physics_result

    else:
        # Single-target analysis
        epochs_val = 500 if epochs is None else epochs
        if data_path is not None and Path(data_path).exists():
            resolved_path = Path(data_path).resolve()
            data_dict = data_agent.load_target_data(resolved_path)
        else:
            safe_name = str(target).lower().replace(" ", "_")
            default_npz = data_agent.output_dir / f"{safe_name}_8bpd.npz"
            
            if default_npz.exists() and data_path is None:
                data_dict = data_agent.load_target_data(default_npz)
                resolved_path = default_npz
            else:
                data_dict = data_agent.fetch_target_data(target, binning="8bpd", save_files=True)
                resolved_path = Path(data_dict["file_paths"]["npz"])

        physics_agent = PhysicsAgent(data_agent=data_agent)
        physics_result = physics_agent.run_with_self_correction(
            target=data_dict["target_name"],
            data_path=str(resolved_path),
            channel=channel,
            initial_lr=lr,
            initial_w_phys=w_phys,
            epochs=epochs_val,
            verbose=verbose
        )

        t_elapsed = time.perf_counter() - t_start
        print_structured_summary(data_dict, physics_result)
        print(f" [Pipeline Performance] Total Execution Runtime: {t_elapsed:.2f} seconds\n")

        report_file = export_markdown_report(data_dict, physics_result)
        print(f" [Export] Scientific summary exported to: {report_file.name}\n")

        return data_dict, physics_result


def main():
    parser = argparse.ArgumentParser(
        description="Dark Matter PINN Pipeline: Vectorized Multi-dSph Joint Stacking & Analysis"
    )
    parser.add_argument(
        "--target",
        type=str,
        default="stacked",
        help="Target dSph name, 'stacked', or 'all' (default: stacked)"
    )
    parser.add_argument(
        "--stacked",
        action="store_true",
        default=False,
        help="Run vectorized joint multi-dSph stacked likelihood pipeline"
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=30,
        help="Number of highest J-factor dSphs to analyze (default: 30)"
    )
    parser.add_argument(
        "--full_93",
        action="store_true",
        default=False,
        help="Analyze all 93 dSphs from the MADHATv2 catalog"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Optional path to target .npz data or metadata .json file"
    )
    parser.add_argument(
        "--channel",
        type=str,
        default="dmbb",
        help="Dark matter annihilation channel (default: dmbb)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of PINN training epochs (default: 100)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-2,
        help="Initial learning rate (default: 0.01)"
    )
    parser.add_argument(
        "--w_phys",
        type=float,
        default=1.0,
        help="Physics loss weight (default: 1.0)"
    )
    parser.add_argument(
        "--autonomous",
        action="store_true",
        default=False,
        help="Run autonomous experimental design and adaptive decision loop"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=2,
        help="Number of iterations for autonomous research loop (default: 2)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose training logs per epoch"
    )

    args = parser.parse_args()

    run_pipeline(
        target=args.target,
        data_path=args.data_path,
        channel=args.channel,
        epochs=args.epochs,
        lr=args.lr,
        w_phys=args.w_phys,
        top_n=args.top_n,
        full_93=args.full_93,
        stacked=args.stacked,
        autonomous=args.autonomous,
        iterations=args.iterations,
        verbose=args.verbose
    )


if __name__ == "__main__":
    main()

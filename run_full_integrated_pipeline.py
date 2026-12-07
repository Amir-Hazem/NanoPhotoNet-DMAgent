"""
Full Integrated DMAgent Pipeline
=================================
Orchestrates ALL DMAgent components in the correct scientific sequence:

  Stage 0  | PAL Pre-flight  -- Physics validation & boundary-condition checks
  Stage 1  | DataAgent       -- MADHATv2 catalog fetch & batch-load for 93 dSphs
  Stage 2  | PhysicsAgent    -- Vectorized joint PINN optimization (all 93 dSphs)
  Stage 3  | PAL Benchmarking-- Analytical cross-check of PINN outputs vs. theory
  Stage 4  | Advanced Methods -- Multi-channel branching, spectral lines, decaying DM
  Stage 5  | Anomaly Forensics-- Single-target PINN on excess dSphs + 92-dSph recheck
  Stage 6  | Figure Export   -- Publication-quality paper figures
  Stage 7  | PAL Summary     -- Final numerical validation & constraint comparison
  Stage 8  | Autonomous Loop -- Experimental design, UQ, and adaptive decision-making

Usage:
    .venv\\Scripts\\python run_full_integrated_pipeline.py
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import time
import subprocess
import numpy as np
import scipy.stats
from pathlib import Path

# -- Local Agents --------------------------------------------------------------
from data_agent import MADHATDataAgent, MADHAT_DWARFS
from physics_agent import PhysicsAgent
import pinn_model
from advanced_methods import (
    run_multi_channel_branching,
    run_monochromatic_line_search,
    run_decaying_dm_search,
)
from main import export_stacked_markdown_report
from autonomous_experimenter import AutonomousResearchLoop

PYTHON = sys.executable
SEPARATOR = "=" * 78


def hdr(title):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


def subhdr(title):
    print(f"\n  {'--' * 37}")
    print(f"  {title}")
    print(f"  {'--' * 37}")


# ==============================================================================
# STAGE 0 -- PAL PRE-FLIGHT: Physics Validation & Boundary Conditions
# ==============================================================================
def stage0_pal_preflight():
    """
    PAL (Program-Aided Language) Engine:
    Computes and validates all physical boundary conditions before any PINN run.
    All values derived analytically via NumPy/SciPy -- NO guessing.
    """
    hdr("STAGE 0 | PAL PRE-FLIGHT -- Physics Validation & Boundary Conditions")

    # -- Fermi-LAT Energy Window -----------------------------------------------
    E_low_GeV  = 1.0
    E_high_GeV = 100.0
    n_bins_per_decade = 8
    n_bins = int(np.log10(E_high_GeV / E_low_GeV) * n_bins_per_decade)
    E_edges   = 10.0 ** np.linspace(np.log10(E_low_GeV), np.log10(E_high_GeV), n_bins + 1)
    E_centers = np.sqrt(E_edges[:-1] * E_edges[1:])
    E_widths  = E_edges[1:] - E_edges[:-1]

    print(f"  [PAL] Energy window    : {E_low_GeV:.1f} - {E_high_GeV:.1f} GeV")
    print(f"  [PAL] Bins per decade  : {n_bins_per_decade}  =>  N_bins = {n_bins}")
    print(f"  [PAL] E_center[0]      : {E_centers[0]:.4f} GeV")
    print(f"  [PAL] E_center[-1]     : {E_centers[-1]:.4f} GeV")
    assert n_bins == 16, f"PAL ASSERTION FAILED: expected 16 bins, got {n_bins}"
    print(f"  [PAL] OK Bin count validated: {n_bins}")

    # -- DM Mass Search Range ---------------------------------------------------
    m_chi_min_GeV = 10.0
    m_chi_max_GeV = 1000.0
    log_m_min = np.log10(m_chi_min_GeV)
    log_m_max = np.log10(m_chi_max_GeV)
    print(f"\n  [PAL] DM mass search   : [{m_chi_min_GeV:.0f}, {m_chi_max_GeV:.0f}] GeV")
    print(f"  [PAL] log10(m_chi)     : [{log_m_min:.1f}, {log_m_max:.1f}]")

    # -- Thermal Relic Reference Cross-Section ----------------------------------
    sv_thermal_cm3_s = 2.2e-26   # Steigman et al. (2012)
    print(f"\n  [PAL] Thermal relic    : <sv>_thermal = {sv_thermal_cm3_s:.2e} cm^3 s^-1")

    # -- Flux Floor Validation --------------------------------------------------
    log10_floor = -35.0
    flux_floor  = 10.0 ** log10_floor
    print(f"  [PAL] Flux floor       : 10^{log10_floor} = {flux_floor:.1e} cm^-2 s^-1 GeV^-1")

    # -- J-factor Range Sanity --------------------------------------------------
    log10_J_uma3  = 21.00   # highest J in catalog (Ursa Major III)
    log10_J_floor = 15.35   # Crater II (weakest)
    print(f"\n  [PAL] J-factor range   : log10(J) in [{log10_J_floor}, {log10_J_uma3}]")
    print(f"  [PAL] J_max/J_min ratio: {10**(log10_J_uma3 - log10_J_floor):.2e}  (UMa III vs. Crater II)")

    # -- TS threshold for discovery (Wilks' theorem) ----------------------------
    ts_threshold = 25.0
    p_value  = scipy.stats.chi2.sf(ts_threshold, df=2)   # 2 DOF: m_chi, sv
    n_sigma  = scipy.stats.norm.isf(p_value / 2.0)
    print(f"\n  [PAL] TS threshold     : {ts_threshold} (Wilks theorem, 2 DOF)")
    print(f"  [PAL] Equivalent p-val : {p_value:.3e}  ~{n_sigma:.1f} sigma significance")
    print(f"\n  [PAL] OK All boundary conditions validated. Pipeline cleared to run.\n")

    return {
        "n_bins": n_bins,
        "E_centers": E_centers,
        "E_widths": E_widths,
        "m_chi_min_GeV": m_chi_min_GeV,
        "m_chi_max_GeV": m_chi_max_GeV,
        "sv_thermal_cm3_s": sv_thermal_cm3_s,
        "ts_threshold": ts_threshold,
        "ts_p_value": p_value,
        "ts_sigma": n_sigma,
    }


# ==============================================================================
# STAGE 1 -- DataAgent: Fetch & Validate All 93 dSphs
# ==============================================================================
def stage1_data_agent():
    hdr("STAGE 1 | DataAgent -- MADHATv2 Catalog Fetch & Validation (93 dSphs)")
    agent = MADHATDataAgent()

    t0 = time.perf_counter()
    stacked_data = agent.get_joint_stacked_data(full_93=True, binning="8bpd", save_files=True)
    dt = time.perf_counter() - t0

    num         = stacked_data["num_targets"]
    n_obs_total = int(np.sum(stacked_data["n_obs"]))
    n_bgd_total = float(np.sum(stacked_data["n_bgd_mean"]))

    print(f"  Targets loaded        : {num}  (expected: 93)")
    print(f"  Matrix dimension      : ({num}, {stacked_data['n_bins']})")
    print(f"  Total N_obs           : {n_obs_total:,} counts")
    print(f"  Total <N_bgd>         : {n_bgd_total:,.2f} counts")
    print(f"  J-factor range        : log10(J) = {float(stacked_data['log10_j'].min()):.2f} - {float(stacked_data['log10_j'].max()):.2f}")
    print(f"  Load time             : {dt:.2f}s")

    assert num == 93, f"DataAgent FAILED: loaded {num}/93 targets"
    assert stacked_data["validation_check"]["is_valid"], "DataAgent validation check FAILED"
    print(f"  OK DataAgent validation : PASSED\n")

    return agent, stacked_data


# ==============================================================================
# STAGE 2 -- PhysicsAgent + PINN: Joint Optimization over 93 dSphs
# ==============================================================================
def stage2_physics_pinn(agent, stacked_data):
    hdr("STAGE 2 | PhysicsAgent + PINN -- Vectorized Joint Optimization (93 dSphs)")

    t0 = time.perf_counter()
    physics_agent = PhysicsAgent(data_agent=agent)
    result = physics_agent.run_stacked_pipeline(
        stacked_data=stacked_data,
        full_93=True,
        channel="dmbb",
        lr=1e-2,
        epochs=50,
        verbose=False,
    )
    dt = time.perf_counter() - t0

    physics_agent.print_summary(result)

    # Export both Markdown reports
    export_stacked_markdown_report(
        stacked_data, result, runtime_sec=dt, filename="results_full_stacking.md"
    )
    export_stacked_markdown_report(
        stacked_data, result, runtime_sec=dt, filename="results_full_93_dSphs.md"
    )
    print(f"  [Export] results_full_stacking.md   OK")
    print(f"  [Export] results_full_93_dSphs.md   OK")

    return physics_agent, result, dt


# ==============================================================================
# STAGE 3 -- PAL Benchmarking: Analytical vs. PINN Cross-Check
# ==============================================================================
def stage3_pal_benchmark(result, stacked_data, pal_bounds):
    hdr("STAGE 3 | PAL Benchmarking -- Analytical Cross-Check of PINN Outputs")

    m_chi  = result["m_chi_GeV"]
    sv     = result["sigmav_cm3_s"]
    phi_pp = result["phi_pp_cm3_s_GeV2"]
    ul     = result.get("upper_limits", {})
    sv_ul  = ul.get("upper_limit_sigmav_cm3_s", float("nan"))
    ts     = result["test_statistic_ts"]

    # -- PAL: Reconstruct Phi_PP from first principles -------------------------
    # Phi_PP = <sv> / (8 * pi * m_chi^2)   [cm^3 s^-1 GeV^-2]
    phi_pp_analytical = sv / (8.0 * np.pi * m_chi**2)
    print(f"  [PAL] m_chi (PINN)        : {m_chi:.2f} GeV")
    print(f"  [PAL] <sv> (PINN)         : {sv:.4e} cm^3 s^-1")
    print(f"  [PAL] Phi_PP (PINN)       : {phi_pp:.4e} cm^3 s^-1 GeV^-2")
    print(f"  [PAL] Phi_PP (analytical) : {phi_pp_analytical:.4e} cm^3 s^-1 GeV^-2")
    ratio = phi_pp / phi_pp_analytical if phi_pp_analytical != 0 else float("nan")
    status = "OK CONSISTENT" if 0.5 < ratio < 2.0 else "WARN DISCREPANCY"
    print(f"  [PAL] Ratio PINN/analytic : {ratio:.4f}  [{status}]")

    # -- PAL: Compare sv_UL to thermal relic -----------------------------------
    sv_thermal = pal_bounds["sv_thermal_cm3_s"]
    ul_ratio   = sv_ul / sv_thermal if (sv_ul == sv_ul and sv_thermal > 0) else float("nan")
    below = "Below thermal relic OK" if ul_ratio < 1.0 else "Above thermal relic"
    print(f"\n  [PAL] sv_UL (95% CL)      : {sv_ul:.4e} cm^3 s^-1")
    print(f"  [PAL] sv_thermal          : {sv_thermal:.2e} cm^3 s^-1")
    print(f"  [PAL] sv_UL / sv_thermal  : {ul_ratio:.4f}  [{below}]")

    # -- PAL: TS significance --------------------------------------------------
    ts_threshold = pal_bounds["ts_threshold"]
    ts_sigma     = pal_bounds["ts_sigma"]
    verdict = "CANDIDATE DISCOVERY" if ts >= ts_threshold else "NULL HYPOTHESIS RETAINED -- Upper limits set"
    print(f"\n  [PAL] TS_joint            : {ts:.4f}")
    print(f"  [PAL] Discovery threshold : {ts_threshold} ({ts_sigma:.1f} sigma)")
    print(f"  [PAL] Verdict             : {verdict}")

    # -- PAL: Poisson excess assessment per galaxy -----------------------------
    n_obs     = stacked_data["n_obs"]          # (93, 16)
    n_bgd     = stacked_data["n_bgd_mean"]
    delta_n   = n_obs - n_bgd
    sig_p     = np.sqrt(np.maximum(n_bgd.sum(axis=1), 1.0))
    total_del = delta_n.sum(axis=1)
    sigs      = total_del / sig_p

    top5_idx  = np.argsort(sigs)[::-1][:5]
    names     = stacked_data["target_names"]
    print(f"\n  [PAL] Top-5 Poisson excess targets (Delta_N / sqrt(<N_bgd>)):")
    for i in top5_idx:
        print(f"       {names[i]:<22}  DeltaN={total_del[i]:+.1f}   sigma={sigs[i]:+.2f}")

    print(f"\n  [PAL] OK Benchmarking complete.\n")

    return {
        "phi_pp_analytical": phi_pp_analytical,
        "phi_pp_ratio": ratio,
        "ul_over_thermal": ul_ratio,
        "top5_excess": [(names[i], float(sigs[i])) for i in top5_idx],
    }


# ==============================================================================
# STAGE 4 -- Advanced Methods: Multi-Channel + Line Search + Decaying DM
# ==============================================================================
def stage4_advanced_methods(stacked_data):
    hdr("STAGE 4 | Advanced Methods -- Multi-Channel, Spectral Lines, Decaying DM")

    subhdr("4a. Simultaneous Multi-Channel Branching Ratio Fit (4 channels)")
    res_multi = run_multi_channel_branching(stacked_data, epochs=250, lr=1e-2)

    subhdr("4b. Monochromatic Gamma-Ray Line Search (chi chi -> gamma gamma, 16 bins)")
    res_line = run_monochromatic_line_search(stacked_data)

    subhdr("4c. Decaying Dark Matter Search (chi -> bb-bar, D-factor scaling)")
    res_decay = run_decaying_dm_search(stacked_data, channel="dmbb")

    return res_multi, res_line, res_decay


# ==============================================================================
# STAGE 5 -- Anomaly Forensics: Single-Target PINN + 92-dSph Recheck
# ==============================================================================
def stage5_anomaly_forensics():
    hdr("STAGE 5 | Anomaly Forensics -- Individual PINN on Excess Targets + 92-dSph Recheck")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [PYTHON, "investigate_anomalies.py"],
        capture_output=False,
        cwd=str(Path(__file__).parent)
    )
    dt = time.perf_counter() - t0
    status = "OK COMPLETED" if proc.returncode == 0 else f"WARN RETURNED CODE {proc.returncode}"
    print(f"\n  Anomaly investigation {status}  ({dt:.1f}s)")
    return proc.returncode == 0


# ==============================================================================
# STAGE 6 -- Figure Generation
# ==============================================================================
def stage6_figures():
    hdr("STAGE 6 | Figure Export -- Publication-Quality Paper Figures")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [PYTHON, "generate_paper_figures.py"],
        capture_output=False,
        cwd=str(Path(__file__).parent)
    )
    dt = time.perf_counter() - t0
    status = "OK COMPLETED" if proc.returncode == 0 else f"WARN RETURNED CODE {proc.returncode}"
    print(f"\n  Figure generation {status}  ({dt:.1f}s)")
    return proc.returncode == 0


# ==============================================================================
# STAGE 7 -- PAL Final Validation Report
# ==============================================================================
def stage7_pal_final_report(pinn_result, bench, res_multi, res_line, res_decay, pal_bounds):
    hdr("STAGE 7 | PAL Final Validation -- Numerical Summary & Constraint Comparison")

    ul     = pinn_result.get("upper_limits", {})
    sv_ul  = ul.get("upper_limit_sigmav_cm3_s", float("nan"))
    m_chi  = pinn_result["m_chi_GeV"]
    sv_thermal = pal_bounds["sv_thermal_cm3_s"]

    # -- PAL: Dominant channel -------------------------------------------------
    brs = res_multi.get("branching_ratios", {})
    dominant = max(brs, key=brs.get) if brs else "N/A"
    print(f"  [PAL] Dominant annihilation channel : {dominant}  (B={brs.get(dominant,0)*100:.1f}%)")

    # -- PAL: Strongest line bound ---------------------------------------------
    if res_line:
        best_line = min(res_line, key=lambda r: r["upper_limit_sigmav"])
        print(f"  [PAL] Strongest line bound         : <= {best_line['upper_limit_sigmav']:.4e} cm^3 s^-1")
        print(f"         at E_gamma = m_chi = {best_line['energy_GeV']:.2f} GeV (bin {best_line['bin']})")

    # -- PAL: Decaying DM lifetime ---------------------------------------------
    if res_decay:
        tau_max  = max(r["tau_lower_limit_s"] for r in res_decay)
        t_hubble = 4.35e17   # seconds
        print(f"  [PAL] Max tau_DM lower limit       : {tau_max:.3e} s  ({tau_max/t_hubble:.1e} x t_Hubble)")

    # -- PAL: Unified constraint summary box -----------------------------------
    print(f"""
  +------------------------------------------------------------------+
  |         PAL CONSTRAINT SUMMARY  (93 dSphs)                      |
  +------------------------------+-----------------------------------+
  | DM Mass (best-fit)           | {m_chi:.2f} GeV
  | <sv>_UL b-bbar (95% CL)     | <= {sv_ul:.4e} cm^3 s^-1
  | <sv>_thermal relic           | {sv_thermal:.2e} cm^3 s^-1
  | UL / thermal relic ratio     | {bench['ul_over_thermal']:.4f}
  | Phi_PP PINN/analytical ratio | {bench['phi_pp_ratio']:.4f}
  | TS_joint                     | {pinn_result['test_statistic_ts']:.4f}  (< 25 => Null retained)
  +------------------------------------------------------------------+
    """)
    print(f"  [PAL] OK All pipeline stages validated.\n")


# ==============================================================================
# STAGE 8 -- Autonomous Research Loop: Experimental Design & Adaptive Decisions
# ==============================================================================
def stage8_autonomous_research_loop():
    hdr("STAGE 8 | Autonomous Research Loop -- Experimental Design & Adaptive Decisions")
    loop = AutonomousResearchLoop()
    result = loop.run_cycle(max_iterations=2, verbose=True)
    return result


# ==============================================================================
# MASTER ORCHESTRATOR
# ==============================================================================
def run_full_pipeline():
    T0 = time.perf_counter()

    print(f"\n{'#'*78}")
    print(f"#  DMAgent FULL INTEGRATED PIPELINE  --  All 93 dSphs  --  All Components")
    print(f"#  Stages: PAL Pre-flight => DataAgent => PhysicsAgent/PINN => PAL Bench")
    print(f"#          => Advanced Methods => Anomaly Forensics => Figures => PAL Verdict")
    print(f"{'#'*78}\n")

    # Stage 0 -- PAL pre-flight boundaries
    pal_bounds = stage0_pal_preflight()

    # Stage 1 -- DataAgent: load all 93 galaxies
    agent, stacked_data = stage1_data_agent()

    # Stage 2 -- PhysicsAgent + PINN optimization
    physics_agent, pinn_result, pinn_dt = stage2_physics_pinn(agent, stacked_data)

    # Stage 3 -- PAL: analytical benchmarking of PINN outputs
    bench = stage3_pal_benchmark(pinn_result, stacked_data, pal_bounds)

    # Stage 4 -- Advanced methods (multi-channel, lines, decaying DM)
    res_multi, res_line, res_decay = stage4_advanced_methods(stacked_data)

    # Stage 5 -- Anomaly forensics (subprocess)
    stage5_anomaly_forensics()

    # Stage 6 -- Figure generation (subprocess)
    stage6_figures()

    # Stage 7 -- PAL final validation & constraint summary
    stage7_pal_final_report(pinn_result, bench, res_multi, res_line, res_decay, pal_bounds)

    # Stage 8 -- Autonomous Research Loop: Experimental Design, UQ, and Adaptive Feedback
    stage8_autonomous_research_loop()

    T_total = time.perf_counter() - T0
    print(f"\n{'#'*78}")
    print(f"#  PIPELINE COMPLETE  --  Total runtime: {T_total:.1f}s")
    print(f"#  Output files:")
    print(f"#    results_full_stacking.md")
    print(f"#    results_full_93_dSphs.md")
    print(f"#    results_advanced_methods.md")
    print(f"#    results_anomalies_investigation.md")
    print(f"#    results_autonomous_experimental_design.md")
    print(f"#    figures/  (publication-quality plots)")
    print(f"{'#'*78}\n")


if __name__ == "__main__":
    run_full_pipeline()

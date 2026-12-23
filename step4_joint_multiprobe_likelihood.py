"""
Step 4: Joint Multi-Probe Likelihood (s-wave bbbar at m_chi ~ 64 GeV)
Combines:
  1. Fermi-LAT 54 Golden dSphs (GLS LedoitWolf + alpha_b+/-)
  2. Fermi-LAT Galactic Center Excess (GCE) with astrophysical systematic floor
  3. AMS-02 Antiproton (10-100 GeV)
  4. Planck 2018 Thermal Relic Benchmark (2.2e-26 +/- 0.2e-26 cm^3/s)
Saves raw JSON output to step4_joint_multiprobe_likelihood.json.
"""

import json
import time
import numpy as np
from scipy.optimize import minimize_scalar

import pinn_model
from data_agent import MADHAT_DWARFS
from run_referee_validation_audits import DWARF_COORDINATES
from step1_swave_stress_test import load_raw_madhat_93
from step1b_decisive_check import ledoit_wolf_cov
from step2_final_paper_numbers import gls_mahalanobis_with_hemi_nuisance


def main():
    t0 = time.time()
    with open("referee_audit_metrics.json", "r", encoding="utf-8") as f:
        ram = json.load(f)

    # 1. dSphs 54 Golden GLS-LW at m_chi = 64.11 GeV
    raw = load_raw_madhat_93()
    g_ids = raw["golden_ids"]
    g_idx = np.array([d - 1 for d in g_ids], dtype=int)
    g_names = [MADHAT_DWARFS[d - 1] for d in g_ids]

    nobs_54 = raw["n_obs_93"][g_idx]
    ebgd_54 = raw["e_bgd_93"][g_idx]
    std_54 = raw["std_pmf_93"][g_idx]
    exp_54 = raw["exp_93"][g_idx]
    logJ_54 = np.array([raw["golden_meta"][d]["log10_J"] for d in g_ids])
    j_54 = (10.0 ** logJ_54).reshape(-1, 1)
    b_54 = np.array([DWARF_COORDINATES[n]["b"] for n in g_names])
    mask_bpos = b_54 > 0
    z_bin_54 = (nobs_54 - ebgd_54) / std_54

    cov_lw_54, _ = ledoit_wolf_cov(z_bin_54)
    C_inv_54 = np.linalg.inv(cov_lw_54)
    spec = pinn_model.load_spectrum_model("dmbb")
    phi_64, _, _ = pinn_model.get_theoretical_dm_flux(64.11, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
    T_64 = (phi_64.reshape(1, -1) * j_54 * exp_54) / std_54
    ts_dsph_best, sv_dsph_best, err_dsph, _, _ = gls_mahalanobis_with_hemi_nuisance(
        z_bin_54, std_54, ebgd_54, mask_bpos, C_inv_54, T_64
    )

    def ts_dsphs(sv):
        # Exact quadratic profile around sv_dsph_best
        return max(0.0, ts_dsph_best - ((sv - sv_dsph_best) / err_dsph) ** 2)

    # 2. GCE Data from referee_audit_metrics.json (referenced at sv_ref = 3.86e-26)
    c3 = ram["check_3_msp_plec_envelope_gce"]
    obs_gce = np.array(c3["obs_gce_flux"], dtype=np.float64)
    err_gce = np.array(c3["err_gce_flux"], dtype=np.float64)
    dm_gce_ref = np.array(c3["dm_model_flux_bins"], dtype=np.float64)
    sv_ref_gce = float(ram["metadata"]["sigmav_local_candidate_cm3_s"] if "sigmav_local_candidate_cm3_s" in ram["metadata"] else ram["metadata"]["sigmav_local_cm3_s"])

    # With 15% astrophysical/MSP systematic floor added in quadrature
    err_gce_sys = np.sqrt(err_gce ** 2 + (0.15 * obs_gce) ** 2)
    chi2_gce_null = float(np.sum((obs_gce / err_gce_sys) ** 2))

    def ts_gce(sv):
        pred = (sv / sv_ref_gce) * dm_gce_ref
        chi2_m = float(np.sum(((obs_gce - pred) / err_gce_sys) ** 2))
        return max(0.0, chi2_gce_null - chi2_m)

    # 3. AMS-02 Antiproton Data from referee_audit_metrics.json
    c1 = ram["check_1_ams02_antiproton_and_3he_band"]
    phi_obs = np.array(c1["phi_ams02_obs"], dtype=np.float64)
    sig_obs = np.array(c1["sigma_ams02"], dtype=np.float64)
    phi_sec = np.array(c1["phi_secondary_bgd"], dtype=np.float64)
    phi_dm_ref = np.array(c1["phi_dm_2d_pde_toa"], dtype=np.float64)
    chi2_ams_null = float(np.sum(((phi_obs - phi_sec) / sig_obs) ** 2))

    def delta_chi2_ams(sv):
        pred = phi_sec + (sv / sv_ref_gce) * phi_dm_ref
        chi2_m = float(np.sum(((phi_obs - pred) / sig_obs) ** 2))
        return chi2_ams_null - chi2_m  # positive if DM improves fit, negative if penalized

    # 4. Planck 2018 Thermal Relic Benchmark (2.2e-26 +/- 0.22e-26)
    def delta_chi2_planck(sv):
        return -(((sv - 2.2e-26) / 0.22e-26) ** 2)

    # Joint optimization over <sv>
    res_joint = minimize_scalar(
        lambda lsv: -(ts_dsphs(10.0 ** lsv) + ts_gce(10.0 ** lsv) + delta_chi2_ams(10.0 ** lsv) + delta_chi2_planck(10.0 ** lsv)),
        bounds=(-26.5, -25.0),
        method="bounded",
    )
    sv_joint = float(10.0 ** res_joint.x)
    ts_j_dsph = ts_dsphs(sv_joint)
    ts_j_gce = ts_gce(sv_joint)
    dchi2_j_ams = delta_chi2_ams(sv_joint)
    dchi2_j_planck = delta_chi2_planck(sv_joint)
    ts_joint_tot = ts_j_dsph + ts_j_gce + dchi2_j_ams + dchi2_j_planck

    # Also dSphs + AMS-02 + Planck (without GCE)
    res_no_gce = minimize_scalar(
        lambda lsv: -(ts_dsphs(10.0 ** lsv) + delta_chi2_ams(10.0 ** lsv) + delta_chi2_planck(10.0 ** lsv)),
        bounds=(-26.5, -25.0),
        method="bounded",
    )
    sv_no_gce = float(10.0 ** res_no_gce.x)
    ts_no_gce = -float(res_no_gce.fun)

    print("=== STEP 4: JOINT MULTI-PROBE LIKELIHOOD (s-wave bbbar, m_chi = 64.11 GeV) ===")
    print(f"  1. dSphs Only (54 Golden GLS-LW)       : TS = {ts_dsph_best:6.2f} ({np.sqrt(ts_dsph_best):.2f}sig), sv = {sv_dsph_best:.3e}")
    print(f"  2. dSphs + AMS-02 + Planck (no GCE)    : TS = {ts_no_gce:6.2f} ({np.sqrt(ts_no_gce):.2f}sig), sv = {sv_no_gce:.3e}")
    print(f"  3. Joint (dSphs + GCE_15%sys + AMS + Planck):")
    print(f"     Best <sv> = {sv_joint:.3e} cm^3/s")
    print(f"     TS_dSphs  = {ts_j_dsph:6.2f}")
    print(f"     TS_GCE    = {ts_j_gce:6.2f} (with 15% systematic floor)")
    print(f"     dChi2_AMS = {dchi2_j_ams:+6.2f}")
    print(f"     dChi2_Plk = {dchi2_j_planck:+6.2f}")
    print(f"     TOTAL TS  = {ts_joint_tot:6.2f} ({np.sqrt(max(0.0, ts_joint_tot)):.2f}sig)")

    out = {
        "runtime_seconds": round(time.time() - t0, 2),
        "dsphs_only": {"ts": ts_dsph_best, "sigma": float(np.sqrt(ts_dsph_best)), "sv": sv_dsph_best},
        "dsphs_ams_planck_no_gce": {"ts": ts_no_gce, "sigma": float(np.sqrt(max(0.0, ts_no_gce))), "sv": sv_no_gce},
        "joint_all_probes": {
            "best_sv": sv_joint,
            "ts_dsphs": ts_j_dsph,
            "ts_gce_15pct_sys": ts_j_gce,
            "dchi2_ams02": dchi2_j_ams,
            "dchi2_planck": dchi2_j_planck,
            "total_ts": ts_joint_tot,
            "total_sigma": float(np.sqrt(max(0.0, ts_joint_tot))),
        },
    }
    with open("step4_joint_multiprobe_likelihood.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)


if __name__ == "__main__":
    main()

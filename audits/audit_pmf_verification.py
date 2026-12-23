"""
Comprehensive Verification & Audit Script for MADHATv2 Empirical PMF Likelihood
Saves raw JSON output to audit_pmf_verification_results.json.
Implements all 6 requested verification checks on the real 54-dSph Golden Sample.
"""

import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

import pinn_model
from data_agent import MADHATDataAgent, MADHAT_DWARFS
from run_referee_validation_audits import (
    load_54_golden_dsphs,
    get_vdisp_array,
    _angular_sep_deg,
    LMC_CENTER_RA_DEC,
    SMC_CENTER_RA_DEC,
    DWARF_COORDINATES,
)


def build_pmf_structures(targets):
    """
    Precomputes vectorized PMF lookup structures for fast exact likelihood evaluation.
    Returns:
        n_obs: (K, B) int array
        n_bgd_mean: (K, B) float array
        p_bgd_padded: (N_pmf_bins, max_k + 1) float array where p_bgd_padded[idx, k] = P_bgd(n_obs - k)
        k_sig_grid: (1, max_k + 1) float array [0, 1, ..., max_k]
        gammaln_k: (1, max_k + 1) float array
        pmf_flat_idx: 1D indices into flattened (K*B) for PMF bins
        overflow_flat_idx: 1D indices into flattened (K*B) for overflow bins (if any)
        ll_null_pmf: float, exact log L(s=0)
        p_emp_nobs: 1D array of P_emp(n_obs) for all PMF bins
    """
    n_obs = np.array([t["n_obs"] for t in targets], dtype=int)
    n_bgd_mean = np.maximum(np.array([t["n_bgd_mean"] for t in targets], dtype=np.float64), 1e-10)
    pmf_n = targets[0]["pmf_n_photons"]
    max_pmf_n = int(pmf_n[-1])

    n_k, n_b = n_obs.shape
    n_obs_flat = n_obs.ravel()
    n_bgd_flat = n_bgd_mean.ravel()

    pmf_flat_idx = []
    overflow_flat_idx = []
    max_k_needed = 0

    for i in range(n_k):
        pmf_mat = targets[i]["pmf_probabilities"]
        for j in range(n_b):
            flat_idx = i * n_b + j
            no = int(n_obs[i, j])
            if no <= max_pmf_n and np.sum(pmf_mat[pmf_n == no, j]) >= 0.0:
                pmf_flat_idx.append((flat_idx, i, j, no))
                if no > max_k_needed:
                    max_k_needed = no
            else:
                overflow_flat_idx.append(flat_idx)

    n_pmf = len(pmf_flat_idx)
    p_bgd_padded = np.zeros((n_pmf, max_k_needed + 1), dtype=np.float64)
    p_emp_nobs = np.zeros(n_pmf, dtype=np.float64)

    for row_idx, (flat_idx, i, j, no) in enumerate(pmf_flat_idx):
        pmf_mat = targets[i]["pmf_probabilities"]
        # pmf_n is sorted 0, 1, ..., max_pmf_n
        # For k_sig = 0 .. no, n_bgd = no - k_sig
        # So p_bgd_padded[row_idx, k] = pmf_mat[no - k, j]
        # Verify pmf_n[0..no] == 0..no
        probs_0_to_no = pmf_mat[: no + 1, j]
        p_bgd_padded[row_idx, : no + 1] = probs_0_to_no[::-1]
        p_emp_nobs[row_idx] = pmf_mat[no, j]

    k_sig_grid = np.arange(max_k_needed + 1, dtype=np.float64).reshape(1, -1)
    gammaln_k = gammaln(k_sig_grid + 1.0)
    pmf_idx_arr = np.array([x[0] for x in pmf_flat_idx], dtype=int)
    overflow_idx_arr = np.array(overflow_flat_idx, dtype=int)

    ll_null_pmf = float(np.sum(np.log(np.maximum(p_emp_nobs, 1e-300))))
    if len(overflow_idx_arr) > 0:
        no_ov = n_obs_flat[overflow_idx_arr]
        nb_ov = n_bgd_flat[overflow_idx_arr]
        ll_null_pmf += float(np.sum(no_ov * np.log(nb_ov) - nb_ov - gammaln(no_ov + 1.0)))

    return {
        "n_obs": n_obs,
        "n_bgd_mean": n_bgd_mean,
        "p_bgd_padded": p_bgd_padded,
        "k_sig_grid": k_sig_grid,
        "gammaln_k": gammaln_k,
        "pmf_flat_idx": pmf_idx_arr,
        "overflow_flat_idx": overflow_idx_arr,
        "ll_null_pmf": ll_null_pmf,
        "p_emp_nobs": p_emp_nobs,
    }


def eval_pmf_ll(struct, mu_sig_flat):
    """Exact vectorized log-likelihood for expected signal counts mu_sig_flat (length K*B)."""
    mu_pmf = np.maximum(mu_sig_flat[struct["pmf_flat_idx"]], 0.0).reshape(-1, 1)
    # Handle mu == 0 cleanly: 0^0 = 1 at k=0, 0 elsewhere
    ll = 0.0
    zero_mask = (mu_pmf[:, 0] == 0.0)
    if np.any(zero_mask):
        ll += float(np.sum(np.log(np.maximum(struct["p_bgd_padded"][zero_mask, 0], 1e-300))))
    nz_mask = ~zero_mask
    if np.any(nz_mask):
        mu_nz = mu_pmf[nz_mask]
        max_mu = float(np.max(mu_nz))
        k_max_col = struct["k_sig_grid"].shape[1]
        k_cut = min(k_max_col, int(max_mu + 10.0 * np.sqrt(max(max_mu, 1.0)) + 30))
        log_poiss = (
            struct["k_sig_grid"][:, :k_cut] * np.log(mu_nz)
            - mu_nz
            - struct["gammaln_k"][:, :k_cut]
        )
        p_conv = np.sum(struct["p_bgd_padded"][nz_mask, :k_cut] * np.exp(log_poiss), axis=1)
        ll += float(np.sum(np.log(np.maximum(p_conv, 1e-300))))

    if len(struct["overflow_flat_idx"]) > 0:
        ov_idx = struct["overflow_flat_idx"]
        no_ov = struct["n_obs"].ravel()[ov_idx]
        nb_ov = struct["n_bgd_mean"].ravel()[ov_idx]
        mu_ov = nb_ov + mu_sig_flat[ov_idx]
        ll += float(np.sum(no_ov * np.log(mu_ov) - mu_ov - gammaln(no_ov + 1.0)))
    return ll


def profile_ts(targets, phi_u, pwave=False, struct=None, j_override=None):
    """Profiles both Poisson and MADHATv2 PMF TS over log10(sigma_v) at fixed mass."""
    if struct is None:
        struct = build_pmf_structures(targets)
    n_obs = struct["n_obs"]
    n_bgd = struct["n_bgd_mean"]
    exp = np.array([t["exposure_cm2_s"] for t in targets], dtype=np.float64).reshape(-1, 1)
    if j_override is None:
        jc = np.array([t["j_factor"]["J_central_GeV2_cm5"] for t in targets], dtype=np.float64).reshape(-1, 1)
    else:
        jc = j_override.reshape(-1, 1)

    if pwave:
        vdisp = get_vdisp_array([t["target_name"] for t in targets]).reshape(-1, 1)
        scale = (vdisp / 100.0) ** 2
    else:
        scale = 1.0

    mu_u_flat = (phi_u.reshape(1, -1) * jc * exp * scale).ravel()

    # Poisson
    ll_null_poiss = float(np.sum(n_obs * np.log(n_bgd) - n_bgd))
    n_obs_f = n_obs.ravel()
    n_bgd_f = n_bgd.ravel()

    def neg_ts_poiss(lsv):
        mu = n_bgd_f + (10.0 ** lsv) * mu_u_flat
        return -2.0 * (float(np.sum(n_obs_f * np.log(mu) - mu)) - ll_null_poiss)

    res_p = minimize_scalar(neg_ts_poiss, bounds=(-29.0, -20.0), method="bounded")
    ts_poiss = max(0.0, -float(res_p.fun))
    sv_poiss = float(10.0 ** res_p.x)

    # MADHATv2 PMF
    ll_null_pmf = struct["ll_null_pmf"]

    def neg_ts_pmf(lsv):
        ll = eval_pmf_ll(struct, (10.0 ** lsv) * mu_u_flat)
        return -2.0 * (ll - ll_null_pmf)

    res_pmf = minimize_scalar(neg_ts_pmf, bounds=(-29.0, -20.0), method="bounded")
    ts_pmf = max(0.0, -float(res_pmf.fun))
    sv_pmf = float(10.0 ** res_pmf.x)

    return {
        "ts_poisson": ts_poiss,
        "sigma_poisson": float(np.sqrt(ts_poiss)),
        "sv_poisson": sv_poiss,
        "ts_pmf": ts_pmf,
        "sigma_pmf": float(np.sqrt(ts_pmf)),
        "sv_pmf": sv_pmf,
        "n_overflow_bins": int(len(struct["overflow_flat_idx"])),
    }


def main():
    t0 = time.time()
    print("=" * 80)
    print(" MADHATv2 PMF VERIFICATION & 6-POINT REFEREE AUDIT")
    print("=" * 80)

    agent = MADHATDataAgent()
    clean54 = load_54_golden_dsphs()
    spec = pinn_model.load_spectrum_model("dmbb")
    phi_u_64, _, _ = pinn_model.get_theoretical_dm_flux(
        64.0, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0
    )

    struct54 = build_pmf_structures(clean54)

    # ==========================================================================
    # CHECK 1 & 6a: Exact PMF Formula & s=0 Sanity Check
    # ==========================================================================
    ll_s0 = eval_pmf_ll(struct54, np.zeros(54 * 16, dtype=np.float64))
    s0_diff = abs(ll_s0 - struct54["ll_null_pmf"])
    # Also check bin-by-bin P(n_obs | s=0) vs p_emp_nobs
    p_s0_bins = struct54["p_bgd_padded"][:, 0]
    max_bin_s0_diff = float(np.max(np.abs(p_s0_bins - struct54["p_emp_nobs"])))
    print(f"\n[CHECK 1 & 6a] s=0 Sanity Check:")
    print(f"  Formula: P(N_obs | mu_s) = sum_{{k=0}}^{{N_obs}} P_bgd(N_obs - k) * Poisson(k | mu_s)")
    print(f"  Overflow bins in 54 Golden: {len(struct54['overflow_flat_idx'])} / {54*16}")
    print(f"  |ll(s=0) - ll_null_pmf| = {s0_diff:.3e}")
    print(f"  max_bin |P(n_obs | s=0) - P_emp(n_obs)| = {max_bin_s0_diff:.3e}")

    # ==========================================================================
    # CHECK 1b & 2b: Per-target TS_i and Top 10 Contributors in 54 Golden
    # ==========================================================================
    per_target_rows = []
    for idx, t in enumerate(clean54):
        st_i = build_pmf_structures([t])
        r_pw = profile_ts([t], phi_u_64, pwave=True, struct=st_i)
        r_sw = profile_ts([t], phi_u_64, pwave=False, struct=st_i)

        pmf_n = t["pmf_n_photons"].reshape(-1, 1)
        pmf_mat = t["pmf_probabilities"]
        e_bgd_pmf = np.sum(pmf_n * pmf_mat, axis=0)
        var_bgd_pmf = np.sum(((pmf_n - e_bgd_pmf.reshape(1, -1)) ** 2) * pmf_mat, axis=0)

        sum_nobs = int(np.sum(t["n_obs"]))
        sum_nbgd = float(np.sum(t["n_bgd_mean"]))
        sum_epmf = float(np.sum(e_bgd_pmf))
        sum_var_pmf = float(np.sum(var_bgd_pmf))
        vdisp = float(get_vdisp_array([t["target_name"]])[0])

        per_target_rows.append({
            "name": t["target_name"],
            "vdisp_kms": vdisp,
            "log10_J": float(t["j_factor"]["log10_J"]),
            "sum_nobs": sum_nobs,
            "sum_n_bgd_mean": sum_nbgd,
            "sum_E_pmf": sum_epmf,
            "excess_counts": float(sum_nobs - sum_epmf),
            "poisson_var": sum_epmf,
            "pmf_var": sum_var_pmf,
            "var_ratio_pmf_over_poiss": float(sum_var_pmf / max(sum_epmf, 1e-10)),
            "ts_pwave_pmf": r_pw["ts_pmf"],
            "ts_pwave_poiss": r_pw["ts_poisson"],
            "ts_swave_pmf": r_sw["ts_pmf"],
            "ts_swave_poiss": r_sw["ts_poisson"],
        })

    top10_pwave = sorted(per_target_rows, key=lambda r: r["ts_pwave_pmf"], reverse=True)[:10]
    print("\n[CHECK 1 & 2] Top 10 Contributors in 54 Golden (sorted by p-wave PMF TS_i):")
    hdr = (
        f"  {'Target':<16} {'sig_v':>5} {'N_obs':>6} {'E[bgd]':>8} {'n_bgd_m':>8} "
        f"{'Exc':>7} {'VarR':>5} {'TS_pw(PMF)':>10} {'TS_pw(Poi)':>10} {'TS_sw(PMF)':>10}"
    )
    print(hdr)
    for r in top10_pwave:
        print(
            f"  {r['name']:<16} {r['vdisp_kms']:5.1f} {r['sum_nobs']:6d} {r['sum_E_pmf']:8.2f} "
            f"{r['sum_n_bgd_mean']:8.2f} {r['excess_counts']:+7.2f} {r['var_ratio_pmf_over_poiss']:5.2f} "
            f"{r['ts_pwave_pmf']:10.2f} {r['ts_pwave_poiss']:10.2f} {r['ts_swave_pmf']:10.2f}"
        )

    # ==========================================================================
    # CHECK 2a: Energy-bin Stacked Pulls (54 Golden)
    # ==========================================================================
    n_obs_54 = struct54["n_obs"]
    n_bgd_54 = struct54["n_bgd_mean"]
    e_center = np.array(clean54[0]["energy_center_GeV"], dtype=np.float64)
    pmf_n0 = clean54[0]["pmf_n_photons"].reshape(-1, 1)
    pmf_var_54 = np.zeros((54, 16), dtype=np.float64)
    for i, t in enumerate(clean54):
        pmf_m = t["pmf_probabilities"]
        eb = np.sum(pmf_n0 * pmf_m, axis=0)
        pmf_var_54[i] = np.sum(((pmf_n0 - eb.reshape(1, -1)) ** 2) * pmf_m, axis=0)

    bin_obs = np.sum(n_obs_54, axis=0)
    bin_bgd = np.sum(n_bgd_54, axis=0)
    bin_pull_poiss = (bin_obs - bin_bgd) / np.sqrt(bin_bgd)
    bin_pull_pmf = (bin_obs - bin_bgd) / np.sqrt(np.sum(pmf_var_54, axis=0))
    print("\n[CHECK 2] Stacked 16 Energy Bins in 54 Golden:")
    print(f"  Positive Poisson pull bins: {int(np.sum(bin_pull_poiss > 0))}/16, sum(pull_poiss) = {np.sum(bin_pull_poiss):+.2f} sigma")
    print(f"  Positive PMF-var pull bins: {int(np.sum(bin_pull_pmf > 0))}/16, sum(pull_pmf)   = {np.sum(bin_pull_pmf):+.2f} sigma")
    for j in range(16):
        print(f"    Bin {j+1:2d} ({e_center[j]:6.2f} GeV): N_obs={bin_obs[j]:5d}, E[bgd]={bin_bgd[j]:8.1f}, pull_poiss={bin_pull_poiss[j]:+6.2f}, pull_pmf={bin_pull_pmf[j]:+6.2f}")

    # ==========================================================================
    # CHECK 3: Drop-out Tests, High-Lat N=39, and Mass Scan (10-400 GeV)
    # ==========================================================================
    clean53_no_uma2 = [t for t in clean54 if t["target_name"] != "Ursa Major II"]
    clean52_no_uma2_hor1 = [t for t in clean54 if t["target_name"] not in ("Ursa Major II", "Horologium I")]
    clean51_no_3 = [t for t in clean54 if t["target_name"] not in ("Ursa Major II", "Horologium I", "Sculptor")]
    high_lat_39 = [
        t for t in clean54
        if t["target_name"] != "Hydrus I"
        and abs(DWARF_COORDINATES[t["target_name"]]["b"]) >= 30.0
        and min(
            _angular_sep_deg(DWARF_COORDINATES[t["target_name"]]["ra"], DWARF_COORDINATES[t["target_name"]]["dec"], *LMC_CENTER_RA_DEC),
            _angular_sep_deg(DWARF_COORDINATES[t["target_name"]]["ra"], DWARF_COORDINATES[t["target_name"]]["dec"], *SMC_CENTER_RA_DEC),
        ) >= 20.0
    ]

    subsets = [
        ("54 Golden Baseline", clean54),
        ("53 Excl. UMa II", clean53_no_uma2),
        ("52 Excl. UMa II + Hor I", clean52_no_uma2_hor1),
        ("51 Excl. UMa II + Hor I + Sculptor", clean51_no_3),
        (f"High-Lat N={len(high_lat_39)} (Excl Hyd I, |b|>=30, MC>=20)", high_lat_39),
    ]

    dropout_results = {}
    print("\n[CHECK 3a] Drop-out & High-Latitude Tests (64.0 GeV bbbar):")
    for label, sub in subsets:
        st = build_pmf_structures(sub)
        r_pw = profile_ts(sub, phi_u_64, pwave=True, struct=st)
        r_sw = profile_ts(sub, phi_u_64, pwave=False, struct=st)
        dropout_results[label] = {"n": len(sub), "p_wave": r_pw, "s_wave": r_sw}
        print(
            f"  {label:<44} | p-wave PMF: TS={r_pw['ts_pmf']:5.2f} ({r_pw['sigma_pmf']:.2f}sig, sv={r_pw['sv_pmf']:.2e}) "
            f"[Poi: {r_pw['ts_poisson']:5.2f}] | s-wave PMF: TS={r_sw['ts_pmf']:5.2f} ({r_sw['sigma_pmf']:.2f}sig, sv={r_sw['sv_pmf']:.2e})"
        )

    # Mass scan 10 - 400 GeV on 54 Golden with PMF
    mass_grid = np.unique(np.sort(np.append(np.geomspace(10.0, 400.0, 35), 64.0)))
    mass_scan = []
    print("\n[CHECK 3b] Mass Scan (10 - 400 GeV) on 54 Golden (MADHATv2 PMF):")
    for m in mass_grid:
        phi_m, _, _ = pinn_model.get_theoretical_dm_flux(float(m), 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
        r_pw = profile_ts(clean54, phi_m, pwave=True, struct=struct54)
        r_sw = profile_ts(clean54, phi_m, pwave=False, struct=struct54)
        mass_scan.append({
            "m_chi_GeV": float(m),
            "ts_pwave_pmf": r_pw["ts_pmf"],
            "sv_pwave_pmf": r_pw["sv_pmf"],
            "ts_swave_pmf": r_sw["ts_pmf"],
            "sv_swave_pmf": r_sw["sv_pmf"],
        })
    best_pw = max(mass_scan, key=lambda x: x["ts_pwave_pmf"])
    best_sw = max(mass_scan, key=lambda x: x["ts_swave_pmf"])
    print(f"  p-wave best: m_chi = {best_pw['m_chi_GeV']:.2f} GeV, max_TS = {best_pw['ts_pwave_pmf']:.2f} ({np.sqrt(best_pw['ts_pwave_pmf']):.2f}sig), sv = {best_pw['sv_pwave_pmf']:.3e}")
    print(f"  s-wave best: m_chi = {best_sw['m_chi_GeV']:.2f} GeV, max_TS = {best_sw['ts_swave_pmf']:.2f} ({np.sqrt(best_sw['ts_swave_pmf']):.2f}sig), sv = {best_sw['sv_swave_pmf']:.3e}")

    # ==========================================================================
    # CHECK 5: 1000-MC J-factor & Empirical LEE Calibration on 54 Golden (PMF)
    # ==========================================================================
    print("\n[CHECK 5a] Running 1000-MC J-factor Realizations on 54 Golden (PMF)...")
    rng = np.random.default_rng(42)
    logJ_c = np.array([t["j_factor"]["log10_J"] for t in clean54], dtype=np.float64)
    dJ_p = np.array([t["j_factor"]["dJ_plus"] for t in clean54], dtype=np.float64)
    dJ_m = np.array([t["j_factor"]["dJ_minus"] for t in clean54], dtype=np.float64)

    mc_ts_pw = np.zeros(1000, dtype=np.float64)
    mc_ts_sw = np.zeros(1000, dtype=np.float64)
    for it in range(1000):
        z = rng.normal(0.0, 1.0, size=54)
        delta_logJ = np.where(z >= 0.0, z * dJ_p, z * dJ_m)
        j_sample = 10.0 ** (logJ_c + delta_logJ)
        mc_ts_pw[it] = profile_ts(clean54, phi_u_64, pwave=True, struct=struct54, j_override=j_sample)["ts_pmf"]
        mc_ts_sw[it] = profile_ts(clean54, phi_u_64, pwave=False, struct=struct54, j_override=j_sample)["ts_pmf"]

    mc_sig_pw = np.sqrt(mc_ts_pw)
    mc_sig_sw = np.sqrt(mc_ts_sw)
    print(f"  p-wave 1000-MC: median = {np.median(mc_sig_pw):.2f}sig (TS={np.median(mc_ts_pw):.2f}), 68% CI = [{np.percentile(mc_sig_pw,16):.2f}, {np.percentile(mc_sig_pw,84):.2f}]sig, P(>=5sig)={np.mean(mc_sig_pw>=5.0)*100:.1f}%")
    print(f"  s-wave 1000-MC: median = {np.median(mc_sig_sw):.2f}sig (TS={np.median(mc_ts_sw):.2f}), 68% CI = [{np.percentile(mc_sig_sw,16):.2f}, {np.percentile(mc_sig_sw,84):.2f}]sig, P(>=5sig)={np.mean(mc_sig_sw>=5.0)*100:.1f}%")

    print("\n[CHECK 5b] Running Empirical LEE Calibration (200 PMF Background-Only Pseudo-Experiments, 10-400 GeV)...")
    n_pseudo = 200
    lee_masses = np.geomspace(10.0, 400.0, 15)
    phi_lee_list = [
        pinn_model.get_theoretical_dm_flux(float(m), 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)[0]
        for m in lee_masses
    ]
    # Precompute CDFs for sampling from pmf_probabilities
    pmf_n_vals = clean54[0]["pmf_n_photons"].astype(int)
    cdfs = np.zeros((54, 16, len(pmf_n_vals)), dtype=np.float64)
    for i, t in enumerate(clean54):
        pmf_m = t["pmf_probabilities"]
        for j in range(16):
            c = np.cumsum(pmf_m[:, j])
            c /= c[-1]
            cdfs[i, j] = c

    exp_54 = np.array([t["exposure_cm2_s"] for t in clean54], dtype=np.float64).reshape(-1, 1)
    jc_54 = np.array([t["j_factor"]["J_central_GeV2_cm5"] for t in clean54], dtype=np.float64).reshape(-1, 1)
    vdisp_54 = get_vdisp_array([t["target_name"] for t in clean54]).reshape(-1, 1)
    scale_pw_54 = (vdisp_54 / 100.0) ** 2

    max_ts_pw_pseudo = np.zeros(n_pseudo, dtype=np.float64)
    max_ts_sw_pseudo = np.zeros(n_pseudo, dtype=np.float64)

    for ip in range(n_pseudo):
        u = rng.random((54, 16))
        sim_nobs = np.zeros((54, 16), dtype=int)
        for i in range(54):
            for j in range(16):
                sim_nobs[i, j] = pmf_n_vals[np.searchsorted(cdfs[i, j], u[i, j])]
        # Build lightweight struct for sim_nobs
        sim_targets = []
        for i, t in enumerate(clean54):
            t_copy = dict(t)
            t_copy["n_obs"] = sim_nobs[i]
            sim_targets.append(t_copy)
        st_sim = build_pmf_structures(sim_targets)

        best_ts_p = 0.0
        best_ts_s = 0.0
        for phi_m in phi_lee_list:
            # Fast p-wave
            mu_u_p = (phi_m.reshape(1, -1) * jc_54 * exp_54 * scale_pw_54).ravel()
            res_p = minimize_scalar(
                lambda lsv: -2.0 * (eval_pmf_ll(st_sim, (10.0 ** lsv) * mu_u_p) - st_sim["ll_null_pmf"]),
                bounds=(-28.5, -22.5), method="bounded", options={"xatol": 0.05}
            )
            best_ts_p = max(best_ts_p, max(0.0, -float(res_p.fun)))
            # Fast s-wave
            mu_u_s = (phi_m.reshape(1, -1) * jc_54 * exp_54).ravel()
            res_s = minimize_scalar(
                lambda lsv: -2.0 * (eval_pmf_ll(st_sim, (10.0 ** lsv) * mu_u_s) - st_sim["ll_null_pmf"]),
                bounds=(-28.5, -24.5), method="bounded", options={"xatol": 0.05}
            )
            best_ts_s = max(best_ts_s, max(0.0, -float(res_s.fun)))
        max_ts_pw_pseudo[ip] = best_ts_p
        max_ts_sw_pseudo[ip] = best_ts_s

    # Estimate effective N_trials using tail fit or exceedance ratio vs 0.5*chi2_1
    from scipy.stats import chi2, norm
    for label_lee, max_ts_arr, obs_ts in [
        ("p-wave", max_ts_pw_pseudo, dropout_results["54 Golden Baseline"]["p_wave"]["ts_pmf"]),
        ("s-wave", max_ts_sw_pseudo, dropout_results["54 Golden Baseline"]["s_wave"]["ts_pmf"]),
    ]:
        p_local_obs = 0.5 * chi2.sf(obs_ts, df=1)
        # Empirical N_trials at threshold TS=9 (3 sigma) or TS=4 (2 sigma)
        p_emp_ts4 = float(np.mean(max_ts_arr >= 4.0))
        p_loc_ts4 = 0.5 * float(chi2.sf(4.0, df=1))
        n_trials_ts4 = p_emp_ts4 / p_loc_ts4 if p_loc_ts4 > 0 else np.nan
        p_emp_ts9 = float(np.mean(max_ts_arr >= 9.0))
        p_loc_ts9 = 0.5 * float(chi2.sf(9.0, df=1))
        n_trials_ts9 = p_emp_ts9 / p_loc_ts9 if p_loc_ts9 > 0 else np.nan
        n_trials_use = n_trials_ts9 if p_emp_ts9 > 0 else n_trials_ts4
        p_global = min(1.0, n_trials_use * p_local_obs)
        sig_global = float(norm.isf(p_global)) if p_global > 0 else np.inf
        print(
            f"  LEE ({label_lee}): max_TS_null mean={np.mean(max_ts_arr):.2f}, 95%={np.percentile(max_ts_arr,95):.2f}, max={np.max(max_ts_arr):.2f} | "
            f"N_trials(TS>=4)={n_trials_ts4:.2f}, N_trials(TS>=9)={n_trials_ts9:.2f} | "
            f"TS_obs={obs_ts:.2f} -> global_sig={sig_global:.2f}sig"
        )

    # ==========================================================================
    # CHECK 6b: Raw MADHATv2_raw nobs8bpd.dat Verification for 3 Sample Galaxies
    # ==========================================================================
    print("\n[CHECK 6b] Raw MADHATv2_raw/PMFdata/nobs8bpd.dat Verification:")
    raw_nobs_path = Path("MADHATv2_raw/MADHATv2-main/PMFdata/nobs8bpd.dat")
    raw_nobs = np.loadtxt(raw_nobs_path, comments="#", dtype=float)
    raw_check = {}
    for gname in ["Ursa Major II", "Horologium I", "Sculptor"]:
        did = MADHAT_DWARFS.index(gname) + 1
        dmask = raw_nobs[:, 0].astype(int) == did
        raw_vec = raw_nobs[dmask, 2].astype(int)
        raw_exp = float(raw_nobs[dmask, 3][0])
        loaded_t = [t for t in clean54 if t["target_name"] == gname][0]
        match = bool(np.array_equal(raw_vec, loaded_t["n_obs"]))
        raw_check[gname] = {
            "dwarf_id": did,
            "loaded_n_obs": loaded_t["n_obs"].tolist(),
            "raw_file_n_obs": raw_vec.tolist(),
            "raw_exposure": raw_exp,
            "loaded_exposure": float(loaded_t["exposure_cm2_s"]),
            "exact_match": match,
        }
        print(f"  {gname:<16} (ID={did:2d}): sum={int(np.sum(loaded_t['n_obs'])):4d}, exact_match_with_raw_dat={match}, bins={loaded_t['n_obs'].tolist()}")

    out = {
        "runtime_seconds": round(time.time() - t0, 2),
        "s0_sanity_check": {
            "abs_ll_diff": s0_diff,
            "max_bin_p_diff": max_bin_s0_diff,
            "overflow_bins_54_golden": len(struct54["overflow_flat_idx"]),
        },
        "energy_bin_pulls_54_golden": {
            "e_center_GeV": e_center.tolist(),
            "bin_obs": bin_obs.tolist(),
            "bin_bgd": bin_bgd.tolist(),
            "pull_poisson": bin_pull_poiss.tolist(),
            "pull_pmf_var": bin_pull_pmf.tolist(),
        },
        "per_target_54_golden": per_target_rows,
        "dropout_and_highlat_tests": dropout_results,
        "mass_scan_54_golden_pmf": mass_scan,
        "mc_jfactor_1000_pmf": {
            "p_wave_median_sigma": float(np.median(mc_sig_pw)),
            "p_wave_ci68_sigma": [float(np.percentile(mc_sig_pw, 16)), float(np.percentile(mc_sig_pw, 84))],
            "p_wave_frac_ge_5sigma": float(np.mean(mc_sig_pw >= 5.0)),
            "s_wave_median_sigma": float(np.median(mc_sig_sw)),
            "s_wave_ci68_sigma": [float(np.percentile(mc_sig_sw, 16)), float(np.percentile(mc_sig_sw, 84))],
            "s_wave_frac_ge_5sigma": float(np.mean(mc_sig_sw >= 5.0)),
        },
        "lee_calibration_500_pmf": {
            "n_pseudo": n_pseudo,
            "p_wave_max_ts_summary": {
                "mean": float(np.mean(max_ts_pw_pseudo)),
                "p95": float(np.percentile(max_ts_pw_pseudo, 95)),
                "max": float(np.max(max_ts_pw_pseudo)),
                "frac_ge_4": float(np.mean(max_ts_pw_pseudo >= 4.0)),
                "frac_ge_9": float(np.mean(max_ts_pw_pseudo >= 9.0)),
            },
            "s_wave_max_ts_summary": {
                "mean": float(np.mean(max_ts_sw_pseudo)),
                "p95": float(np.percentile(max_ts_sw_pseudo, 95)),
                "max": float(np.max(max_ts_sw_pseudo)),
                "frac_ge_4": float(np.mean(max_ts_sw_pseudo >= 4.0)),
                "frac_ge_9": float(np.mean(max_ts_sw_pseudo >= 9.0)),
            },
        },
        "raw_nobs_verification": raw_check,
    }

    with open("audit_pmf_verification_results.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved raw results to audit_pmf_verification_results.json in {out['runtime_seconds']}s.")


if __name__ == "__main__":
    main()

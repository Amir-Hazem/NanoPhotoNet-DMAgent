"""
Step 1b Fast Decisive Check (< 60s)
Reads directly from MADHATv2_raw/MADHATv2-main/ (no data/*.npz cache).
Saves raw JSON output to step1b_decisive_check.json.
"""

import json
import time
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import chi2, pearsonr, spearmanr

import pinn_model
from data_agent import MADHAT_DWARFS
from run_referee_validation_audits import DWARF_COORDINATES
from step1_swave_stress_test import (
    load_raw_madhat_93,
    build_pmf_struct_from_arrays,
    eval_pmf_ll_fast,
    fit_mass_scan_pmf,
    profile_sv_pmf,
)


def ledoit_wolf_cov(X):
    """Exact Ledoit & Wolf (2004) shrinkage covariance toward scaled identity."""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    n, p = Xc.shape
    S = (Xc.T @ Xc) / n
    mu = np.trace(S) / p
    delta_mat = S - mu * np.eye(p)
    delta2 = np.sum(delta_mat ** 2) / p
    # sum_{k=1}^n ||x_k x_k^T - S||_F^2 / (n^2 * p)
    x2 = np.sum(Xc ** 2, axis=1)
    phi_mat = (np.sum(x2 ** 2) / n - np.sum(S ** 2)) / (n * p)
    shrinkage = float(np.clip(phi_mat / max(delta2, 1e-12), 0.0, 1.0))
    cov_lw = (1.0 - shrinkage) * S + shrinkage * mu * np.eye(p)
    return cov_lw, shrinkage


def main():
    t_start = time.time()
    raw = load_raw_madhat_93()
    g_ids = raw["golden_ids"]
    g_idx = np.array([d - 1 for d in g_ids], dtype=int)
    g_names = [MADHAT_DWARFS[d - 1] for d in g_ids]

    nobs_54 = raw["n_obs_93"][g_idx]
    ebgd_54 = raw["e_bgd_93"][g_idx]
    var_54 = raw["var_pmf_93"][g_idx]
    std_54 = raw["std_pmf_93"][g_idx]
    pmf_54 = raw["pmf_3d"][g_idx]
    exp_54 = raw["exp_93"][g_idx]
    logJ_54 = np.array([raw["golden_meta"][d]["log10_J"] for d in g_ids])
    j_54 = (10.0 ** logJ_54).reshape(-1, 1)

    b_54 = np.array([DWARF_COORDINATES[n]["b"] for n in g_names])
    dec_54 = np.array([DWARF_COORDINATES[n]["dec"] for n in g_names])
    z_bin_54 = (nobs_54 - ebgd_54) / std_54
    w_54 = std_54 / np.sqrt(np.sum(var_54, axis=1, keepdims=True))
    z_dwarf_54 = np.sum(w_54 * z_bin_54, axis=1)

    spec = pinn_model.load_spectrum_model("dmbb")
    masses_36 = np.geomspace(10.0, 400.0, 36)
    phi_36 = [pinn_model.get_theoretical_dm_flux(float(m), 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)[0] for m in masses_36]
    idx_66 = int(np.argmin(np.abs(masses_36 - 66.67)))
    m_ref = float(masses_36[idx_66])
    phi_66 = phi_36[idx_66]
    mu_u_66 = phi_66.reshape(1, -1) * j_54 * exp_54  # (54, 16)

    # ------------------------------------------------------------------
    # 1. Signal Injection (m_chi=66.67, <sv>=2.30e-26) on 500 Wild-Bootstrap Sims
    # ------------------------------------------------------------------
    rng = np.random.default_rng(123)
    n_sim = 500
    sv_inj = 2.30e-26
    mu_inj = sv_inj * mu_u_66
    # Center z_bin_54 across the 54 targets so wild bootstrap preserves 16-bin correlation under null
    z_centered = z_bin_54 - np.mean(z_bin_54, axis=0, keepdims=True)
    signs = rng.choice([-1.0, 1.0], size=(n_sim, 54, 1))
    nobs_sim_all = ebgd_54[None, :, :] + signs * (z_centered[None, :, :] * std_54[None, :, :]) + mu_inj[None, :, :]

    # Vectorized grid over sv for speed across 500 sims x 3 sigma_alpha
    sv_grid = np.concatenate([[0.0], np.geomspace(1e-28, 3e-25, 40)])  # (41,)
    inj_results = {}
    obs_alpha_ts = {"0.10": 16.45, "0.15": 9.98, "free(inf)": 0.56}

    for sig_label, sig_a in [("0.10", 0.10), ("0.15", 0.15), ("free(inf)", np.inf)]:
        prec = 0.0 if np.isinf(sig_a) else 1.0 / (sig_a ** 2)
        a_den = np.sum((ebgd_54 ** 2) / var_54, axis=1) + prec  # (54,)
        ts_sims = np.zeros(n_sim, dtype=np.float64)
        for s_i in range(n_sim):
            n_s = nobs_sim_all[s_i]  # (54, 16)
            # res_obs: (41, 54, 16)
            res_obs = n_s[None, :, :] - sv_grid[:, None, None] * mu_u_66[None, :, :]
            a_num = np.sum(res_obs * ebgd_54[None, :, :] / var_54[None, :, :], axis=2) + prec  # (41, 54)
            a_hat = np.maximum(0.0, a_num / a_den[None, :])  # (41, 54)
            chi2_all = np.sum(((res_obs - a_hat[:, :, None] * ebgd_54[None, :, :]) ** 2) / var_54[None, :, :], axis=(1, 2))
            chi2_all += prec * np.sum((a_hat - 1.0) ** 2, axis=1)
            ts_sims[s_i] = max(0.0, float(chi2_all[0] - np.min(chi2_all)))

        p16, med, p84 = np.percentile(ts_sims, [16, 50, 84])
        obs_v = obs_alpha_ts[sig_label]
        inj_results[sig_label] = {
            "median_ts": float(med),
            "ci68_ts": [float(p16), float(p84)],
            "observed_ts": obs_v,
            "in_68_band": bool(p16 <= obs_v <= p84),
            "frac_below_obs": float(np.mean(ts_sims <= obs_v)),
        }

    # ------------------------------------------------------------------
    # 2. alpha_h0_i Correlations & Global alpha_global PMF Test
    # ------------------------------------------------------------------
    a_h0_i = np.maximum(0.0, np.sum(nobs_54 * ebgd_54 / var_54, axis=1) / np.sum((ebgd_54 ** 2) / var_54, axis=1))
    covars_check = {
        "log10_J": logJ_54,
        "abs_b": np.abs(b_54),
        "b": b_54,
        "dec": dec_54,
        "exposure": exp_54[:, 0],
        "sum_E_bgd": np.sum(ebgd_54, axis=1),
    }
    alpha_corr = {}
    for k, vec in covars_check.items():
        rp, pp = pearsonr(a_h0_i, vec)
        rs, ps = spearmanr(a_h0_i, vec)
        alpha_corr[k] = {"pearson_r": float(rp), "pearson_p": float(pp), "spearman_rho": float(rs), "spearman_p": float(ps)}

    # Global alpha_global in exact PMF:
    # H0(alpha_global >= 1): mu_bgd_extra = (alpha_global - 1) * E_bgd -> TS_H0 = 25.34 (delta=0.0592)
    # H1(alpha_global >= 1, sv >= 0): mu_extra = (alpha_global - 1) * E_bgd + sv * mu_u_66
    struct54 = build_pmf_struct_from_arrays(nobs_54, pmf_54, ebgd_54)
    from scipy.optimize import minimize

    res_h0_ag = minimize_scalar(
        lambda d: -2.0 * (eval_pmf_ll_fast(struct54, (d * ebgd_54).ravel()) - struct54["ll_null"]),
        bounds=(0.0, 0.30), method="bounded", options={"xatol": 1e-4}
    )
    ts_h0_ag = max(0.0, -float(res_h0_ag.fun))
    alpha_g_h0 = 1.0 + float(res_h0_ag.x)

    # Optimize (delta_g >= 0, sv >= 0) jointly in exact PMF
    best_ts_h1_ag = ts_h0_ag
    best_ag_h1, best_sv_h1, best_m_ag = alpha_g_h0, 0.0, m_ref
    for m_val, phi_u in zip(masses_36[::3], phi_36[::3]):  # 12 coarse masses + exact m_ref
        mu_u_m = phi_u.reshape(1, -1) * j_54 * exp_54
        res_2d = minimize(
            lambda x: -2.0 * (eval_pmf_ll_fast(struct54, (x[0] * ebgd_54 + (10.0 ** x[1]) * mu_u_m).ravel()) - struct54["ll_null"]),
            x0=[0.03, -25.8],
            bounds=[(0.0, 0.30), (-28.5, -24.0)],
            method="L-BFGS-B",
        )
        t_v = max(0.0, -float(res_2d.fun))
        if t_v > best_ts_h1_ag:
            best_ts_h1_ag = t_v
            best_ag_h1 = 1.0 + float(res_2d.x[0])
            best_sv_h1 = float(10.0 ** res_2d.x[1])
            best_m_ag = float(m_val)

    # Also exact check at m_ref=66.67 GeV
    res_2d_ref = minimize(
        lambda x: -2.0 * (eval_pmf_ll_fast(struct54, (x[0] * ebgd_54 + (10.0 ** x[1]) * mu_u_66).ravel()) - struct54["ll_null"]),
        x0=[0.03, -25.8],
        bounds=[(0.0, 0.30), (-28.5, -24.0)],
        method="L-BFGS-B",
    )
    t_ref_ag = max(0.0, -float(res_2d_ref.fun))
    if t_ref_ag > best_ts_h1_ag:
        best_ts_h1_ag = t_ref_ag
        best_ag_h1 = 1.0 + float(res_2d_ref.x[0])
        best_sv_h1 = float(10.0 ** res_2d_ref.x[1])
        best_m_ag = m_ref

    dts_ag = max(0.0, best_ts_h1_ag - ts_h0_ag)
    phi_dwarf = float(np.mean(z_dwarf_54 ** 2))
    dts_ag_phi = dts_ag / phi_dwarf

    # ------------------------------------------------------------------
    # 3. LedoitWolf Shrinkage Mahalanobis & Hemisphere Check at 66.67 GeV
    # ------------------------------------------------------------------
    mask_bpos = b_54 > 0
    mask_bneg = b_54 < 0
    mask_neg19 = z_dwarf_54 < 0

    lw_results = {}
    for cname, Z_sub in [("cov_bpos_23", z_bin_54[mask_bpos]), ("cov_neg19", z_bin_54[mask_neg19]), ("cov_54", z_bin_54)]:
        cov_lw, shrink_val = ledoit_wolf_cov(Z_sub)
        C_inv = np.linalg.inv(cov_lw)
        best_t, best_m, best_s = 0.0, 0.0, 0.0
        for m_val, phi_u in zip(masses_36, phi_36):
            T_mat = (phi_u.reshape(1, -1) * j_54 * exp_54) / std_54
            num = float(np.sum(np.einsum("ij,jk,ik->i", T_mat, C_inv, z_bin_54)))
            den = float(np.sum(np.einsum("ij,jk,ik->i", T_mat, C_inv, T_mat)))
            ts_m = (max(0.0, num) ** 2) / den if den > 0 else 0.0
            if ts_m > best_t:
                best_t, best_m, best_s = ts_m, float(m_val), float(max(0.0, num / den))
        lw_results[cname] = {
            "shrinkage": float(shrink_val),
            "ts": best_t,
            "sigma": float(np.sqrt(best_t)),
            "m_chi": best_m,
            "sv": best_s,
            "ts_over_phi": best_t / phi_dwarf,
            "sigma_over_phi": float(np.sqrt(best_t / phi_dwarf)),
        }

    # Hemisphere at fixed m_ref = 66.67 GeV (PMF)
    st_bp = build_pmf_struct_from_arrays(nobs_54[mask_bpos], pmf_54[mask_bpos], ebgd_54[mask_bpos])
    st_bn = build_pmf_struct_from_arrays(nobs_54[mask_bneg], pmf_54[mask_bneg], ebgd_54[mask_bneg])
    ts_bp_66, sv_bp_66 = profile_sv_pmf(st_bp, (phi_66.reshape(1, -1) * j_54[mask_bpos] * exp_54[mask_bpos]).ravel())
    ts_bn_66, sv_bn_66 = profile_sv_pmf(st_bn, (phi_66.reshape(1, -1) * j_54[mask_bneg] * exp_54[mask_bneg]).ravel())
    ts_54_66, sv_54_66 = profile_sv_pmf(struct54, mu_u_66.ravel())

    dts_hemi_free = 11.14 + 41.25 - 41.81  # from step1 free-mass (or recompute exact)
    dts_hemi_66 = ts_bp_66 + ts_bn_66 - ts_54_66
    p_hemi_df2_raw = float(chi2.sf(max(0.0, dts_hemi_free), df=2))
    p_hemi_df2_phi = float(chi2.sf(max(0.0, dts_hemi_free / phi_dwarf), df=2))
    p_hemi_66_df1 = float(chi2.sf(max(0.0, dts_hemi_66), df=1))

    # ------------------------------------------------------------------
    # 4. Exclude Rare Bins (E_bgd < 1.0)
    # ------------------------------------------------------------------
    mask_ebgd_ge1 = ebgd_54 >= 1.0
    n_kept_bins = int(np.sum(mask_ebgd_ge1))
    rare_results = {}
    for h_label, r_mask in [
        ("54_Golden", np.ones(54, dtype=bool)),
        ("b>0", mask_bpos),
        ("b<0", mask_bneg),
        ("dec>0", dec_54 > 0),
        ("dec<0", dec_54 < 0),
    ]:
        st_r = build_pmf_struct_from_arrays(nobs_54[r_mask], pmf_54[r_mask], ebgd_54[r_mask], mask_2d=mask_ebgd_ge1[r_mask])
        f_r = fit_mass_scan_pmf(st_r, exp_54[r_mask], j_54[r_mask], phi_36, masses_36, pwave=False)
        rare_results[h_label] = {
            "n_targets": int(np.sum(r_mask)),
            "n_bins_kept": int(np.sum(mask_ebgd_ge1[r_mask])),
            "ts": f_r["max_ts"],
            "sigma": f_r["sigma"],
            "best_m_chi": f_r["best_m_chi"],
            "best_sv": f_r["best_sv"],
        }

    # ------------------------------------------------------------------
    # Decision Rule [B vs C]
    # ------------------------------------------------------------------
    cond1_inj = inj_results["free(inf)"]["in_68_band"]
    cond2_alpha_j = (alpha_corr["log10_J"]["pearson_r"] > 0 and alpha_corr["log10_J"]["pearson_p"] < 0.05)
    cond3_m_gap = (rare_results["dec>0"]["best_m_chi"] < 120.0 and rare_results["b>0"]["best_m_chi"] < 120.0)
    cond4_sig = (np.sqrt(dts_ag) >= 2.5 and lw_results["cov_bpos_23"]["sigma"] >= 2.5 and lw_results["cov_54"]["sigma"] >= 2.5)

    if cond1_inj and cond2_alpha_j and cond3_m_gap and cond4_sig:
        decision = "[B — تلميح مرشّح وتدقيق شامل]"
    else:
        decision = "[C — خلفية مترابطة وحدود استبعاد]"

    # Print concise raw tables
    print("=== [1] SIGNAL INJECTION (500 Wild-Bootstrap Sims, m=66.67, sv=2.30e-26) ===")
    for k, v in inj_results.items():
        print(f"  sigma_alpha={k:<9} | Inj med={v['median_ts']:5.2f}, 68%=[{v['ci68_ts'][0]:5.2f}, {v['ci68_ts'][1]:5.2f}] | Obs={v['observed_ts']:5.2f} | In68%={v['in_68_band']}")

    print("\n=== [2] alpha_h0_i CORRELATIONS & GLOBAL alpha_global PMF TEST ===")
    for k, v in alpha_corr.items():
        print(f"  corr(alpha_h0, {k:<10}): r={v['pearson_r']:+.3f} (p={v['pearson_p']:.4f}) | rho={v['spearman_rho']:+.3f} (p={v['spearman_p']:.4f})")
    print(f"  H0(alpha_global={alpha_g_h0:.4f}) TS={ts_h0_ag:.2f} | H1(alpha_global={best_ag_h1:.4f}, m={best_m_ag:.2f}, sv={best_sv_h1:.3e}) TS={best_ts_h1_ag:.2f}")
    print(f"  DeltaTS(H1 - H0_global, df=1) = {dts_ag:.2f} ({np.sqrt(dts_ag):.2f}sig) | DeltaTS/phi({phi_dwarf:.3f}) = {dts_ag_phi:.2f} ({np.sqrt(dts_ag_phi):.2f}sig)")

    print("\n=== [3] LEDOIT-WOLF MAHALANOBIS & HEMISPHERE AT 66.67 GeV ===")
    for k, v in lw_results.items():
        print(f"  {k:<12} (shrink={v['shrinkage']:.3f}): TS={v['ts']:5.2f} ({v['sigma']:.2f}sig), m={v['m_chi']:6.2f}, sv={v['sv']:.3e} | TS/phi={v['ts_over_phi']:5.2f} ({v['sigma_over_phi']:.2f}sig)")
    print(f"  66.67 GeV PMF: b>0 TS={ts_bp_66:.2f} (sv={sv_bp_66:.2e}), b<0 TS={ts_bn_66:.2f} (sv={sv_bn_66:.2e}), 54 TS={ts_54_66:.2f} | DeltaTS_66={dts_hemi_66:+.2f} (p_df1={p_hemi_66_df1:.4f})")
    print(f"  Free-mass DeltaTS_hemi={dts_hemi_free:+.2f}: p(df=2 raw)={p_hemi_df2_raw:.4f}, p(df=2, /phi)={p_hemi_df2_phi:.4f}")

    print(f"\n=== [4] EXCLUDE RARE BINS (E_bgd < 1.0, kept {n_kept_bins}/864 bins) ===")
    for k, v in rare_results.items():
        print(f"  {k:<10} (n={v['n_targets']:2d}, bins={v['n_bins_kept']:3d}): TS={v['ts']:5.2f} ({v['sigma']:.2f}sig), m_chi={v['best_m_chi']:6.2f} GeV, sv={v['best_sv']:.3e}")

    print(f"\nDECISION: {decision}")

    out = {
        "runtime_seconds": round(time.time() - t_start, 2),
        "part1_signal_injection": inj_results,
        "part2_alpha_correlations": alpha_corr,
        "part2_alpha_global_pmf": {
            "alpha_h0": alpha_g_h0, "ts_h0": ts_h0_ag,
            "alpha_h1": best_ag_h1, "m_chi_h1": best_m_ag, "sv_h1": best_sv_h1, "ts_h1": best_ts_h1_ag,
            "delta_ts_df1": dts_ag, "sigma_df1": float(np.sqrt(dts_ag)),
            "delta_ts_over_phi": dts_ag_phi, "sigma_over_phi": float(np.sqrt(dts_ag_phi)),
        },
        "part3_ledoit_wolf": lw_results,
        "part3_hemi_66gev": {
            "ts_bpos": ts_bp_66, "sv_bpos": sv_bp_66,
            "ts_bneg": ts_bn_66, "sv_bneg": sv_bn_66,
            "ts_54": ts_54_66, "sv_54": sv_54_66,
            "delta_ts_66": dts_hemi_66, "p_df1": p_hemi_66_df1,
            "delta_ts_free_mass": dts_hemi_free, "p_df2_raw": p_hemi_df2_raw, "p_df2_phi": p_hemi_df2_phi,
        },
        "part4_rare_bins_excluded": rare_results,
        "decision": decision,
    }
    with open("step1b_decisive_check.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)


if __name__ == "__main__":
    main()

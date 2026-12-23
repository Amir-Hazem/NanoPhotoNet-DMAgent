"""
Step 1c Confounder Disentanglement, True cov_54 LEE, Actual p-wave Stress Test, and b<0 LOO
Reads directly from MADHATv2_raw/MADHATv2-main/ (no data/*.npz cache).
Saves raw JSON output to step1c_confounder_and_lee.json.
"""

import json
import time
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2, norm, pearsonr, spearmanr, rankdata

import pinn_model
from data_agent import MADHAT_DWARFS
from run_referee_validation_audits import DWARF_COORDINATES
from pwave_stacked_pinn import get_vdisp_array
from step1_swave_stress_test import (
    load_raw_madhat_93,
    build_pmf_struct_from_arrays,
    eval_pmf_ll_fast,
    profile_sv_pmf,
    partial_corr,
)
from step1b_decisive_check import ledoit_wolf_cov


def main():
    t0 = time.time()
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
    vdisp_54 = get_vdisp_array(g_names).reshape(-1, 1)
    scale_pw_54 = (vdisp_54 / 100.0) ** 2

    b_54 = np.array([DWARF_COORDINATES[n]["b"] for n in g_names])
    mask_bpos = b_54 > 0
    mask_bneg = b_54 < 0

    z_bin_54 = (nobs_54 - ebgd_54) / std_54
    z_dwarf_54 = np.sum((std_54 / np.sqrt(np.sum(var_54, axis=1, keepdims=True))) * z_bin_54, axis=1)
    phi_dwarf = float(np.mean(z_dwarf_54 ** 2))

    spec = pinn_model.load_spectrum_model("dmbb")
    masses_36 = np.geomspace(10.0, 400.0, 36)
    phi_36 = [pinn_model.get_theoretical_dm_flux(float(m), 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)[0] for m in masses_36]
    idx_66 = int(np.argmin(np.abs(masses_36 - 66.67)))
    m_ref = float(masses_36[idx_66])
    phi_66 = phi_36[idx_66]
    mu_u_66 = phi_66.reshape(1, -1) * j_54 * exp_54
    mu_u_66_pw = mu_u_66 * scale_pw_54

    struct54 = build_pmf_struct_from_arrays(nobs_54, pmf_54, ebgd_54)

    # ------------------------------------------------------------------
    # 1. Disentangle b and log10_J + Hemisphere-Specific Background PMF Test
    # ------------------------------------------------------------------
    a_h0_i = np.maximum(0.0, np.sum(nobs_54 * ebgd_54 / var_54, axis=1) / np.sum((ebgd_54 ** 2) / var_54, axis=1))
    rp_bj, pp_bj = pearsonr(b_54, logJ_54)
    rs_bj, ps_bj = spearmanr(b_54, logJ_54)

    rp_aj_b, pp_aj_b = partial_corr(a_h0_i, logJ_54, b_54.reshape(-1, 1))
    rp_ab_j, pp_ab_j = partial_corr(a_h0_i, b_54, logJ_54.reshape(-1, 1))

    rs_aj_b, ps_aj_b = partial_corr(rankdata(a_h0_i), rankdata(logJ_54), rankdata(b_54).reshape(-1, 1))
    rs_ab_j, ps_ab_j = partial_corr(rankdata(a_h0_i), rankdata(b_54), rankdata(logJ_54).reshape(-1, 1))

    # H0(alpha_bpos >= 1, alpha_bneg >= 1) in exact PMF
    res_h0_hemi = minimize(
        lambda x: -2.0 * (eval_pmf_ll_fast(struct54, (np.where(mask_bpos[:, None], x[0], x[1]) * ebgd_54).ravel()) - struct54["ll_null"]),
        x0=[0.01, 0.08],
        bounds=[(0.0, 0.40), (0.0, 0.40)],
        method="L-BFGS-B",
    )
    ts_h0_hemi = max(0.0, -float(res_h0_hemi.fun))
    abp_h0, abn_h0 = 1.0 + float(res_h0_hemi.x[0]), 1.0 + float(res_h0_hemi.x[1])

    # H1(alpha_bpos, alpha_bneg, sv * J * exp) at 66.67 GeV
    res_h1_66 = minimize(
        lambda x: -2.0 * (eval_pmf_ll_fast(struct54, (np.where(mask_bpos[:, None], x[0], x[1]) * ebgd_54 + (10.0 ** x[2]) * mu_u_66).ravel()) - struct54["ll_null"]),
        x0=[0.01, 0.05, -25.8],
        bounds=[(0.0, 0.40), (0.0, 0.40), (-28.5, -24.0)],
        method="L-BFGS-B",
    )
    ts_h1_66 = max(0.0, -float(res_h1_66.fun))
    dts_hemi_66 = max(0.0, ts_h1_66 - ts_h0_hemi)

    # Scan across masses_36 (stride 3 for speed + exact m_ref)
    best_ts_h1_scan, best_m_scan, best_sv_scan, best_abp_scan, best_abn_scan = ts_h1_66, m_ref, float(10.0 ** res_h1_66.x[2]), 1.0 + float(res_h1_66.x[0]), 1.0 + float(res_h1_66.x[1])
    for m_val, phi_u in zip(masses_36[::3], phi_36[::3]):
        mu_m = phi_u.reshape(1, -1) * j_54 * exp_54
        r_m = minimize(
            lambda x: -2.0 * (eval_pmf_ll_fast(struct54, (np.where(mask_bpos[:, None], x[0], x[1]) * ebgd_54 + (10.0 ** x[2]) * mu_m).ravel()) - struct54["ll_null"]),
            x0=[0.01, 0.05, -25.8],
            bounds=[(0.0, 0.40), (0.0, 0.40), (-28.5, -24.0)],
            method="L-BFGS-B",
        )
        tv = max(0.0, -float(r_m.fun))
        if tv > best_ts_h1_scan:
            best_ts_h1_scan = tv
            best_m_scan = float(m_val)
            best_sv_scan = float(10.0 ** r_m.x[2])
            best_abp_scan = 1.0 + float(r_m.x[0])
            best_abn_scan = 1.0 + float(r_m.x[1])
    dts_hemi_scan = max(0.0, best_ts_h1_scan - ts_h0_hemi)

    # ------------------------------------------------------------------
    # 2. True LEE for cov_54 (1000 sims, no double /phi) + Post-Subtraction LW
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    cov_lw_54, shrink_54 = ledoit_wolf_cov(z_bin_54)
    C_inv_54 = np.linalg.inv(cov_lw_54)
    L_54 = np.linalg.cholesky(cov_lw_54)

    T_36 = np.array([(phi_u.reshape(1, -1) * j_54 * exp_54) / std_54 for phi_u in phi_36])
    TC = np.einsum("mij,jk->mik", T_36, C_inv_54)
    den_36 = np.sum(TC * T_36, axis=(1, 2))

    Z_sim = rng.normal(0.0, 1.0, size=(1000, 54, 16)) @ L_54.T
    num_sim = np.einsum("mik,pik->pm", TC, Z_sim)
    max_ts_cov54_lee = np.max((np.maximum(0.0, num_sim) ** 2) / den_36.reshape(1, -1), axis=1)

    obs_ts_cov54 = 17.05
    p_loc_cov54 = float(0.5 * chi2.sf(obs_ts_cov54, df=1))
    k9 = int(np.sum(max_ts_cov54_lee >= 9.0))
    k4 = int(np.sum(max_ts_cov54_lee >= 4.0))
    nt_9 = (k9 / 1000.0) / float(0.5 * chi2.sf(9.0, df=1))
    nt_4 = (k4 / 1000.0) / float(0.5 * chi2.sf(4.0, df=1))
    nt_use = nt_9 if k9 >= 5 else nt_4
    p_glob_cov54 = min(1.0, nt_use * p_loc_cov54)
    sig_glob_cov54 = float(norm.isf(p_glob_cov54)) if p_glob_cov54 > 0 else np.inf

    # Recompute LedoitWolf after subtracting (m=66.67, sv=1.86e-26)
    z_bin_sub = (nobs_54 - ebgd_54 - 1.86e-26 * mu_u_66) / std_54
    cov_lw_sub, shrink_sub = ledoit_wolf_cov(z_bin_sub)
    C_inv_sub = np.linalg.inv(cov_lw_sub)
    best_t_sub, best_m_sub, best_sv_sub = 0.0, 0.0, 0.0
    for m_val, phi_u in zip(masses_36, phi_36):
        T_m = (phi_u.reshape(1, -1) * j_54 * exp_54) / std_54
        nm = float(np.sum(np.einsum("ij,jk,ik->i", T_m, C_inv_sub, z_bin_54)))
        dn = float(np.sum(np.einsum("ij,jk,ik->i", T_m, C_inv_sub, T_m)))
        tm = (max(0.0, nm) ** 2) / dn if dn > 0 else 0.0
        if tm > best_t_sub:
            best_t_sub, best_m_sub, best_sv_sub = tm, float(m_val), float(max(0.0, nm / dn))

    # ------------------------------------------------------------------
    # 3. Actual p-wave Stress Test (alpha_global PMF + LedoitWolf cov_54)
    # ------------------------------------------------------------------
    res_h0_ag = minimize(
        lambda x: -2.0 * (eval_pmf_ll_fast(struct54, (x[0] * ebgd_54).ravel()) - struct54["ll_null"]),
        x0=[0.05], bounds=[(0.0, 0.30)], method="L-BFGS-B"
    )
    ts_h0_ag = max(0.0, -float(res_h0_ag.fun))

    res_pw_ag = minimize(
        lambda x: -2.0 * (eval_pmf_ll_fast(struct54, (x[0] * ebgd_54 + (10.0 ** x[1]) * mu_u_66_pw).ravel()) - struct54["ll_null"]),
        x0=[0.03, -23.2], bounds=[(0.0, 0.30), (-27.0, -20.5)], method="L-BFGS-B"
    )
    ts_pw_ag = max(0.0, -float(res_pw_ag.fun))
    dts_pw_ag = max(0.0, ts_pw_ag - ts_h0_ag)

    # LedoitWolf(cov_54) for p-wave
    best_t_pw_lw, best_m_pw_lw, best_sv_pw_lw = 0.0, 0.0, 0.0
    for m_val, phi_u in zip(masses_36, phi_36):
        T_m = (phi_u.reshape(1, -1) * j_54 * exp_54 * scale_pw_54) / std_54
        nm = float(np.sum(np.einsum("ij,jk,ik->i", T_m, C_inv_54, z_bin_54)))
        dn = float(np.sum(np.einsum("ij,jk,ik->i", T_m, C_inv_54, T_m)))
        tm = (max(0.0, nm) ** 2) / dn if dn > 0 else 0.0
        if tm > best_t_pw_lw:
            best_t_pw_lw, best_m_pw_lw, best_sv_pw_lw = tm, float(m_val), float(max(0.0, nm / dn))

    # ------------------------------------------------------------------
    # 4. b < 0 Leave-One-Out at 66.67 GeV (top 5 contributors)
    # ------------------------------------------------------------------
    bneg_indices = np.where(mask_bneg)[0]
    st_bn = build_pmf_struct_from_arrays(nobs_54[bneg_indices], pmf_54[bneg_indices], ebgd_54[bneg_indices])
    ts_bn_base, sv_bn_base = profile_sv_pmf(st_bn, (phi_66.reshape(1, -1) * j_54[bneg_indices] * exp_54[bneg_indices]).ravel())

    loo_bneg = []
    for drop_pos, orig_i in enumerate(bneg_indices):
        keep = np.delete(bneg_indices, drop_pos)
        st_k = build_pmf_struct_from_arrays(nobs_54[keep], pmf_54[keep], ebgd_54[keep])
        ts_k, sv_k = profile_sv_pmf(st_k, (phi_66.reshape(1, -1) * j_54[keep] * exp_54[keep]).ravel())
        loo_bneg.append({
            "dropped": g_names[orig_i],
            "ts_remaining": ts_k,
            "sigma_remaining": float(np.sqrt(ts_k)),
            "delta_ts": ts_k - ts_bn_base,
            "sv_remaining": sv_k,
        })
    loo_top5 = sorted(loo_bneg, key=lambda r: r["delta_ts"])[:5]

    # Print raw tables only
    print("=== [1] DISENTANGLE b & log10_J + HEMI-SPECIFIC BACKGROUND PMF ===")
    print(f"  corr(b, log10_J)                 : Pearson r={rp_bj:+.3f} (p={pp_bj:.4f}) | Spearman rho={rs_bj:+.3f} (p={ps_bj:.4f})")
    print(f"  partial_corr(alpha_h0, logJ | b) : Pearson r={rp_aj_b:+.3f} (p={pp_aj_b:.4f}) | Spearman rho={rs_aj_b:+.3f} (p={ps_aj_b:.4f})")
    print(f"  partial_corr(alpha_h0, b | logJ) : Pearson r={rp_ab_j:+.3f} (p={pp_ab_j:.4f}) | Spearman rho={rs_ab_j:+.3f} (p={ps_ab_j:.4f})")
    print(f"  H0(alpha_b+={abp_h0:.4f}, alpha_b-={abn_h0:.4f}) TS={ts_h0_hemi:.2f}")
    print(f"  H1(66.67 GeV, a+={1+res_h1_66.x[0]:.4f}, a-={1+res_h1_66.x[1]:.4f}, sv={10**res_h1_66.x[2]:.3e}) TS={ts_h1_66:.2f} | DeltaTS={dts_hemi_66:.2f} ({np.sqrt(dts_hemi_66):.2f}sig)")
    print(f"  H1(scan, m={best_m_scan:.2f}, a+={best_abp_scan:.4f}, a-={best_abn_scan:.4f}, sv={best_sv_scan:.3e}) TS={best_ts_h1_scan:.2f} | DeltaTS={dts_hemi_scan:.2f} ({np.sqrt(dts_hemi_scan):.2f}sig)")

    print("\n=== [2] TRUE LEE FOR cov_54 (1000 SIMS) & POST-SUBTRACTION LEDOIT-WOLF ===")
    print(f"  cov_54 LEE: mean={np.mean(max_ts_cov54_lee):.2f}, p95={np.percentile(max_ts_cov54_lee,95):.2f}, max={np.max(max_ts_cov54_lee):.2f} | N_trials(>=4)={nt_4:.2f}, N_trials(>=9)={nt_9:.2f}")
    print(f"  TS=17.05: p_local={p_loc_cov54:.2e}, p_global={p_glob_cov54:.2e}, global_sig={sig_glob_cov54:.2f}sig")
    print(f"  Post-subtraction LW (shrink={shrink_sub:.3f} vs {shrink_54:.3f}): TS={best_t_sub:.2f} ({np.sqrt(best_t_sub):.2f}sig), m={best_m_sub:.2f}, sv={best_sv_sub:.3e}")

    print("\n=== [3] ACTUAL p-wave STRESS TEST ===")
    print(f"  p-wave alpha_global (66.67 GeV): TS_H0={ts_h0_ag:.2f}, TS_H1={ts_pw_ag:.2f}, DeltaTS={dts_pw_ag:.2f} ({np.sqrt(dts_pw_ag):.2f}sig), sv={10**res_pw_ag.x[1]:.3e}")
    print(f"  p-wave LedoitWolf(cov_54)      : TS={best_t_pw_lw:.2f} ({np.sqrt(best_t_pw_lw):.2f}sig), m={best_m_pw_lw:.2f}, sv={best_sv_pw_lw:.3e} | TS/phi={best_t_pw_lw/phi_dwarf:.2f} ({np.sqrt(best_t_pw_lw/phi_dwarf):.2f}sig)")

    print(f"\n=== [4] b<0 LEAVE-ONE-OUT AT 66.67 GeV (baseline TS={ts_bn_base:.2f}, sv={sv_bn_base:.2e}) ===")
    for r in loo_top5:
        print(f"  Drop {r['dropped']:<16}: TS={r['ts_remaining']:5.2f} ({r['sigma_remaining']:.2f}sig), DeltaTS={r['delta_ts']:+6.2f}, sv={r['sv_remaining']:.2e}")

    out = {
        "runtime_seconds": round(time.time() - t0, 2),
        "part1_disentangle_b_logJ": {
            "corr_b_log10J": {"pearson": [float(rp_bj), float(pp_bj)], "spearman": [float(rs_bj), float(ps_bj)]},
            "partial_alpha_logJ_given_b": {"pearson": [rp_aj_b, pp_aj_b], "spearman": [rs_aj_b, ps_aj_b]},
            "partial_alpha_b_given_logJ": {"pearson": [rp_ab_j, pp_ab_j], "spearman": [rs_ab_j, ps_ab_j]},
            "hemi_bgd_pmf": {
                "ts_h0": ts_h0_hemi, "alpha_bpos_h0": abp_h0, "alpha_bneg_h0": abn_h0,
                "ts_h1_66": ts_h1_66, "delta_ts_66": dts_hemi_66, "sigma_66": float(np.sqrt(dts_hemi_66)),
                "ts_h1_scan": best_ts_h1_scan, "m_chi_scan": best_m_scan, "sv_scan": best_sv_scan,
                "delta_ts_scan": dts_hemi_scan, "sigma_scan": float(np.sqrt(dts_hemi_scan)),
            },
        },
        "part2_cov54_lee_and_postsub": {
            "n_trials_ge4": float(nt_4), "n_trials_ge9": float(nt_9),
            "p_local": p_loc_cov54, "p_global": float(p_glob_cov54), "global_sig": sig_glob_cov54,
            "post_sub_lw": {"shrinkage": float(shrink_sub), "ts": best_t_sub, "sigma": float(np.sqrt(best_t_sub)), "m_chi": best_m_sub, "sv": best_sv_sub},
        },
        "part3_actual_pwave": {
            "alpha_global_66": {"ts_h0": ts_h0_ag, "ts_h1": ts_pw_ag, "delta_ts": dts_pw_ag, "sigma": float(np.sqrt(dts_pw_ag)), "sv": float(10.0 ** res_pw_ag.x[1])},
            "ledoit_wolf_cov54": {"ts": best_t_pw_lw, "sigma": float(np.sqrt(best_t_pw_lw)), "m_chi": best_m_pw_lw, "sv": best_sv_pw_lw, "ts_over_phi": best_t_pw_lw / phi_dwarf},
        },
        "part4_bneg_loo_top5": {"baseline_ts": ts_bn_base, "baseline_sv": sv_bn_base, "top5": loo_top5},
    }
    with open("step1c_confounder_and_lee.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)


if __name__ == "__main__":
    main()

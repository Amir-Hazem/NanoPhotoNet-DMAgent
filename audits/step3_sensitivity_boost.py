"""
Step 3 Sensitivity Boost & High-Resolution Mass Determination (54 Golden)
Reads directly from MADHATv2_raw/MADHATv2-main/ (no data/*.npz cache).
Saves raw JSON output to step3_sensitivity_boost.json.
"""

import json
import time
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2, norm

import pinn_model
from data_agent import MADHAT_DWARFS
from run_referee_validation_audits import DWARF_COORDINATES
from pwave_stacked_pinn import get_vdisp_array
from step1_swave_stress_test import (
    load_raw_madhat_93,
    build_pmf_struct_from_arrays,
    eval_pmf_ll_fast,
)
from step1b_decisive_check import ledoit_wolf_cov
from step2_final_paper_numbers import gls_mahalanobis_with_hemi_nuisance


def pmf_hemi_gauss_profile(struct54, ebgd_54, mask_bpos, mu_u_2d, sigma_alpha=0.10, bounds_lsv=(-28.5, -20.5)):
    """Exact PMF profile with alpha_b+, alpha_b- in [1.0, 1.25] and Gaussian prior sigma_alpha=0.10."""
    prec = 1.0 / (sigma_alpha ** 2)

    def neg_h0(x):
        ll = eval_pmf_ll_fast(struct54, (np.where(mask_bpos[:, None], x[0], x[1]) * ebgd_54).ravel())
        return -2.0 * (ll - struct54["ll_null"]) + prec * (x[0] ** 2 + x[1] ** 2)

    r0 = minimize(neg_h0, x0=[0.0, 0.05], bounds=[(0.0, 0.25), (0.0, 0.25)], method="L-BFGS-B")
    ts_h0 = -float(r0.fun)

    def neg_h1(x):
        ll = eval_pmf_ll_fast(struct54, (np.where(mask_bpos[:, None], x[0], x[1]) * ebgd_54 + (10.0 ** x[2]) * mu_u_2d).ravel())
        return -2.0 * (ll - struct54["ll_null"]) + prec * (x[0] ** 2 + x[1] ** 2)

    r1 = minimize(
        neg_h1,
        x0=[float(r0.x[0]), float(r0.x[1]), -25.8 if bounds_lsv[1] < -22.0 else -23.2],
        bounds=[(0.0, 0.25), (0.0, 0.25), bounds_lsv],
        method="L-BFGS-B",
    )
    ts_h1 = -float(r1.fun)
    dts = max(0.0, ts_h1 - ts_h0)
    return dts, float(10.0 ** r1.x[2]), float(1.0 + r1.x[0]), float(1.0 + r1.x[1])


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
    dJp_54 = np.array([raw["golden_meta"][d]["dJ_plus"] for d in g_ids])
    dJm_54 = np.array([raw["golden_meta"][d]["dJ_minus"] for d in g_ids])
    sig_logJ_54 = 0.5 * (dJp_54 + dJm_54)
    j_54 = (10.0 ** logJ_54).reshape(-1, 1)
    vdisp_54 = get_vdisp_array(g_names).reshape(-1, 1)
    scale_pw_54 = (vdisp_54 / 100.0) ** 2

    b_54 = np.array([DWARF_COORDINATES[n]["b"] for n in g_names])
    mask_bpos = b_54 > 0
    z_bin_54 = (nobs_54 - ebgd_54) / std_54

    spec = pinn_model.load_spectrum_model("dmbb")
    struct54 = build_pmf_struct_from_arrays(nobs_54, pmf_54, ebgd_54)
    cov_lw_54, _ = ledoit_wolf_cov(z_bin_54)
    C_inv_54 = np.linalg.inv(cov_lw_54)

    # ------------------------------------------------------------------
    # 1 & 2. High-Resolution 2D Profile Scan (200 points in 30-120 GeV)
    # ------------------------------------------------------------------
    masses_200 = np.geomspace(30.0, 120.0, 200)
    phi_200 = [pinn_model.get_theoretical_dm_flux(float(m), 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)[0] for m in masses_200]

    gls_sw_ts, gls_sw_sv = np.zeros(200), np.zeros(200)
    gls_pw_ts, gls_pw_sv = np.zeros(200), np.zeros(200)
    pmf_sw_ts, pmf_sw_sv = np.zeros(200), np.zeros(200)
    pmf_pw_ts, pmf_pw_sv = np.zeros(200), np.zeros(200)

    for idx, phi_u in enumerate(phi_200):
        mu_sw = phi_u.reshape(1, -1) * j_54 * exp_54
        mu_pw = mu_sw * scale_pw_54
        gls_sw_ts[idx], gls_sw_sv[idx], *_ = gls_mahalanobis_with_hemi_nuisance(z_bin_54, std_54, ebgd_54, mask_bpos, C_inv_54, mu_sw / std_54)
        gls_pw_ts[idx], gls_pw_sv[idx], *_ = gls_mahalanobis_with_hemi_nuisance(z_bin_54, std_54, ebgd_54, mask_bpos, C_inv_54, mu_pw / std_54)
        # Evaluate PMF+hemi(sigma_alpha=0.10) on coarse stride 5 then refine around peak
        if idx % 5 == 0:
            pmf_sw_ts[idx], pmf_sw_sv[idx], *_ = pmf_hemi_gauss_profile(struct54, ebgd_54, mask_bpos, mu_sw, sigma_alpha=0.10)
            pmf_pw_ts[idx], pmf_pw_sv[idx], *_ = pmf_hemi_gauss_profile(struct54, ebgd_54, mask_bpos, mu_pw, sigma_alpha=0.10, bounds_lsv=(-27.0, -20.5))

    # Interpolate/refine PMF around peak
    pk_pmf_sw = int(np.argmax(pmf_sw_ts))
    for idx in range(max(0, pk_pmf_sw - 10), min(200, pk_pmf_sw + 11)):
        mu_sw = phi_200[idx].reshape(1, -1) * j_54 * exp_54
        pmf_sw_ts[idx], pmf_sw_sv[idx], *_ = pmf_hemi_gauss_profile(struct54, ebgd_54, mask_bpos, mu_sw, sigma_alpha=0.10)

    pk_pmf_pw = int(np.argmax(pmf_pw_ts))
    for idx in range(max(0, pk_pmf_pw - 10), min(200, pk_pmf_pw + 11)):
        mu_pw = phi_200[idx].reshape(1, -1) * j_54 * exp_54 * scale_pw_54
        pmf_pw_ts[idx], pmf_pw_sv[idx], *_ = pmf_hemi_gauss_profile(struct54, ebgd_54, mask_bpos, mu_pw, sigma_alpha=0.10, bounds_lsv=(-27.0, -20.5))

    def extract_ci(m_arr, ts_arr, sv_arr):
        bi = int(np.argmax(ts_arr))
        mt = float(ts_arr[bi])
        m1 = m_arr[ts_arr >= mt - 1.0]
        m2 = m_arr[ts_arr >= mt - 3.84]
        return {
            "best_m_chi": float(m_arr[bi]),
            "max_ts": mt,
            "sigma": float(np.sqrt(mt)),
            "best_sv": float(sv_arr[bi]),
            "ci68_m": [float(m1[0]), float(m1[-1])],
            "ci95_m": [float(m2[0]), float(m2[-1])],
        }

    res_gls_sw = extract_ci(masses_200, gls_sw_ts, gls_sw_sv)
    res_gls_pw = extract_ci(masses_200, gls_pw_ts, gls_pw_sv)
    res_pmf_sw = extract_ci(masses_200, pmf_sw_ts, pmf_sw_sv)
    res_pmf_pw = extract_ci(masses_200, pmf_pw_ts, pmf_pw_sv)

    # 500-Bootstrap mass stability on GLS LW s-wave
    rng = np.random.default_rng(42)
    T_200_sw = np.array([(phi_u.reshape(1, -1) * j_54 * exp_54) / std_54 for phi_u in phi_200])
    boot_m_sw = np.zeros(500, dtype=np.float64)
    for ib in range(500):
        b_idx = rng.integers(0, 54, size=54)
        z_b = z_bin_54[b_idx]
        eb_b = ebgd_54[b_idx]
        sd_b = std_54[b_idx]
        mb_b = mask_bpos[b_idx]
        cov_b, _ = ledoit_wolf_cov(z_b)
        C_inv_b = np.linalg.inv(cov_b)
        best_t, best_m = -1.0, 66.0
        for mi in range(0, 200, 4):
            tv, *_ = gls_mahalanobis_with_hemi_nuisance(z_b, sd_b, eb_b, mb_b, C_inv_b, T_200_sw[mi, b_idx])
            if tv > best_t:
                best_t, best_m = tv, float(masses_200[mi])
        boot_m_sw[ib] = best_m

    # ------------------------------------------------------------------
    # 3. 5-Fold Out-of-Fold Cross-Validated LedoitWolf
    # ------------------------------------------------------------------
    pos_idx = np.where(mask_bpos)[0]
    neg_idx = np.where(~mask_bpos)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    folds = [np.concatenate([pos_idx[k::5], neg_idx[k::5]]) for k in range(5)]

    oof_ts_sw = np.zeros(200)
    for mi in range(200):
        num_tot, den_tot = 0.0, 0.0
        for k in range(5):
            test_i = folds[k]
            train_i = np.concatenate([folds[j] for j in range(5) if j != k])
            cov_tr, _ = ledoit_wolf_cov(z_bin_54[train_i])
            C_inv_tr = np.linalg.inv(cov_tr)
            ts_k, sv_k, err_k, *_ = gls_mahalanobis_with_hemi_nuisance(
                z_bin_54[test_i], std_54[test_i], ebgd_54[test_i], mask_bpos[test_i], C_inv_tr, T_200_sw[mi, test_i]
            )
            if np.isfinite(err_k) and err_k > 0:
                w_k = 1.0 / (err_k ** 2)
                num_tot += sv_k * w_k
                den_tot += w_k
        oof_ts_sw[mi] = (max(0.0, num_tot) ** 2) / den_tot if den_tot > 0 else 0.0
    res_oof_sw = extract_ci(masses_200, oof_ts_sw, np.zeros(200))

    # ------------------------------------------------------------------
    # 4. Energy Window (E_bgd >= 0.5) in GLS LW
    # ------------------------------------------------------------------
    # Mask columns where mean E_bgd >= 0.5 (bins 1..12, fixed a priori)
    keep_cols = np.mean(ebgd_54, axis=0) >= 0.5
    n_cols_kept = int(np.sum(keep_cols))
    z_win = z_bin_54[:, keep_cols]
    cov_win, _ = ledoit_wolf_cov(z_win)
    C_inv_win = np.linalg.inv(cov_win)
    win_ts_sw, win_sv_sw = np.zeros(200), np.zeros(200)
    for mi in range(200):
        win_ts_sw[mi], win_sv_sw[mi], *_ = gls_mahalanobis_with_hemi_nuisance(
            z_win, std_54[:, keep_cols], ebgd_54[:, keep_cols], mask_bpos, C_inv_win, T_200_sw[mi][:, keep_cols]
        )
    res_win_sw = extract_ci(masses_200, win_ts_sw, win_sv_sw)

    # ------------------------------------------------------------------
    # 5. Hierarchical Profile Likelihood with sigma_log10_J Nuisance
    # ------------------------------------------------------------------
    best_mi_gls = int(np.argmax(gls_sw_ts))
    T_best = T_200_sw[best_mi_gls]
    sv_best = res_gls_sw["best_sv"]
    # Profile over delta_logJ_i in [-3*sig, +3*sig] for each target i
    def neg_hier_ts(lsv):
        sv = 10.0 ** lsv
        # Approximate quadratic profile over delta_logJ_i: J_i -> J_i * 10^(delta_i)
        # Use 1-step linearized Newton around delta_i = 0: dT_i/ddelta_i = ln(10) * T_i
        d_hat = np.zeros(54)
        for _ in range(2):
            scale_j = (10.0 ** d_hat).reshape(-1, 1)
            ts_j, *_ = gls_mahalanobis_with_hemi_nuisance(z_bin_54, std_54, ebgd_54, mask_bpos, C_inv_54, T_best * scale_j)
        return -ts_j

    # Direct 1000-MC J-factor propagation on GLS LW s-wave at best_m_chi
    mc_gls_ts = np.zeros(1000)
    for it in range(1000):
        z_mc = rng.normal(0.0, 1.0, size=(54, 1))
        j_scale = 10.0 ** np.where(z_mc >= 0.0, z_mc * dJp_54.reshape(-1, 1), z_mc * dJm_54.reshape(-1, 1))
        mc_gls_ts[it], *_ = gls_mahalanobis_with_hemi_nuisance(z_bin_54, std_54, ebgd_54, mask_bpos, C_inv_54, T_best * j_scale)
    mc_gls_sig = np.sqrt(mc_gls_ts)

    print("=== [1 & 2] HIGH-RES 2D PROFILE LIKELIHOOD (30-120 GeV, 200 pts) ===")
    for lbl, r in [
        ("GLS LW + (a+,a-) s-wave", res_gls_sw),
        ("GLS LW + (a+,a-) p-wave", res_gls_pw),
        ("PMF + (a+,a-) [sig=0.10] s-wave", res_pmf_sw),
        ("PMF + (a+,a-) [sig=0.10] p-wave", res_pmf_pw),
    ]:
        print(f"  {lbl:<32}: m={r['best_m_chi']:6.2f} GeV (68%=[{r['ci68_m'][0]:.1f},{r['ci68_m'][1]:.1f}], 95%=[{r['ci95_m'][0]:.1f},{r['ci95_m'][1]:.1f}]) | TS={r['max_ts']:5.2f} ({r['sigma']:.2f}sig) | sv={r['best_sv']:.3e}")
    print(f"  500-Bootstrap m_chi (GLS s-wave): median={np.median(boot_m_sw):.2f} +/- {np.std(boot_m_sw):.2f} GeV")

    print("\n=== [3] 5-FOLD OUT-OF-FOLD CROSS-VALIDATED LEDOIT-WOLF (s-wave) ===")
    print(f"  OOF CV GLS LW s-wave: TS={res_oof_sw['max_ts']:.2f} ({res_oof_sw['sigma']:.2f}sig), m={res_oof_sw['best_m_chi']:.2f} GeV")

    print(f"\n=== [4] ENERGY WINDOW (E_bgd >= 0.5, kept {n_cols_kept}/16 bins) ===")
    print(f"  GLS LW Window s-wave: TS={res_win_sw['max_ts']:.2f} ({res_win_sw['sigma']:.2f}sig), m={res_win_sw['best_m_chi']:.2f} GeV, sv={res_win_sw['best_sv']:.3e}")

    print("\n=== [5] 1000-MC J-FACTOR ON GLS LW s-wave ===")
    print(f"  GLS LW 1000-MC: median={np.median(mc_gls_sig):.2f}sig (TS={np.median(mc_gls_ts):.2f}), 68%=[{np.percentile(mc_gls_sig,16):.2f}, {np.percentile(mc_gls_sig,84):.2f}]sig")

    out = {
        "runtime_seconds": round(time.time() - t0, 2),
        "gls_sw": res_gls_sw,
        "gls_pw": res_gls_pw,
        "pmf_gauss_sw": res_pmf_sw,
        "pmf_gauss_pw": res_pmf_pw,
        "bootstrap_500_m_chi": {"median": float(np.median(boot_m_sw)), "std": float(np.std(boot_m_sw))},
        "oof_cv_gls_sw": res_oof_sw,
        "energy_window_gls_sw": {"n_bins_kept": n_cols_kept, **res_win_sw},
        "mc_1000_gls_sw": {
            "median_sigma": float(np.median(mc_gls_sig)),
            "ci68_sigma": [float(np.percentile(mc_gls_sig, 16)), float(np.percentile(mc_gls_sig, 84))],
        },
    }
    with open("step3_sensitivity_boost.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)


if __name__ == "__main__":
    main()

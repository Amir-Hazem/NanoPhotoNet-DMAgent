"""
Step 1 Independent Statistical Stress-Test for s-wave + MADHATv2 PMF
Reads directly from MADHATv2_raw/MADHATv2-main/ (no data/*.npz cache).
Saves raw JSON output to step1_swave_stress_test.json.
"""

import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln
from scipy.stats import chi2, norm, pearsonr, spearmanr, ttest_ind, mannwhitneyu

import pinn_model
from data_agent import (
    MADHAT_DWARFS,
    ENERGY_BIN_CENTER_8BPD,
    ENERGY_BIN_WIDTH_8BPD,
)
from run_referee_validation_audits import (
    DWARF_COORDINATES,
    LMC_CENTER_RA_DEC,
    SMC_CENTER_RA_DEC,
    _angular_sep_deg,
)
from pwave_stacked_pinn import get_vdisp_array


RAW_DIR = Path("MADHATv2_raw/MADHATv2-main")
PMF_FILE = RAW_DIR / "PMFdata" / "pmf8bpd.dat"
NOBS_FILE = RAW_DIR / "PMFdata" / "nobs8bpd.dat"
SET0_FILE = RAW_DIR / "Input" / "set0.dat"
SET2_FILE = RAW_DIR / "Input" / "set2.dat"
SETWUM_FILE = RAW_DIR / "Input" / "set0wumiii.dat"


def parse_set_file(path):
    out = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            out[int(p[0])] = {
                "log10_J": float(p[1]),
                "dJ_plus": float(p[2]),
                "dJ_minus": float(p[3]),
            }
    return out


def load_raw_madhat_93():
    """Loads all 93 targets directly from MADHATv2_raw without data/*.npz."""
    pmf_raw = np.loadtxt(PMF_FILE, comments="#", dtype=float)
    nobs_raw = np.loadtxt(NOBS_FILE, comments="#", dtype=float)
    n_photons = pmf_raw[:, 0].astype(int)
    probs_all = pmf_raw[:, 1:]  # (1078, 1488)

    assert pmf_raw.shape[1] == 1 + 93 * 16
    assert nobs_raw.shape[0] == 93 * 16
    assert np.array_equal(n_photons, np.arange(len(n_photons)))

    set0 = parse_set_file(SET0_FILE)
    set2 = parse_set_file(SET2_FILE)
    setwum = parse_set_file(SETWUM_FILE)

    n_obs_93 = np.zeros((93, 16), dtype=int)
    exp_93 = np.zeros((93, 16), dtype=np.float64)
    exp_changed_names = []

    for did in range(1, 94):
        drows = nobs_raw[nobs_raw[:, 0].astype(int) == did]
        assert len(drows) == 16, f"Dwarf {did} has {len(drows)} rows"
        bins = drows[:, 1].astype(int)
        # Check bin ordering & completeness (either 1..16 or 0..15)
        assert np.array_equal(bins, np.arange(1, 17)) or np.array_equal(bins, np.arange(16)), (
            f"Dwarf {did} invalid bin indices: {bins}"
        )
        n_obs_93[did - 1] = drows[:, 2].astype(int)
        exp_vec = drows[:, 3].astype(np.float64)
        exp_93[did - 1] = exp_vec
        if not np.allclose(exp_vec, exp_vec[0], rtol=1e-12, atol=0.0):
            exp_changed_names.append(MADHAT_DWARFS[did - 1])

    pmf_3d = probs_all.reshape(len(n_photons), 93, 16).transpose(1, 2, 0)  # (93, 16, 1078)
    # Normalize safety check
    col_sums = np.sum(pmf_3d, axis=2)
    assert np.allclose(col_sums, 1.0, atol=1e-3)

    e_bgd_93 = np.sum(pmf_3d * n_photons.reshape(1, 1, -1), axis=2)
    var_pmf_93 = np.sum(pmf_3d * ((n_photons.reshape(1, 1, -1) - e_bgd_93[:, :, None]) ** 2), axis=2)
    std_pmf_93 = np.sqrt(np.maximum(var_pmf_93, 1e-12))

    # Build 54 Golden indices (set0 + Segue 2 from set2, no UMa III, no Carina III)
    golden_meta = {}
    for did, info in set0.items():
        name = MADHAT_DWARFS[did - 1]
        if name not in ("Ursa Major III", "Carina III"):
            golden_meta[did] = {**info, "source_set": "set0.dat"}
    for did, info in set2.items():
        if did not in golden_meta:
            name = MADHAT_DWARFS[did - 1]
            if name not in ("Ursa Major III", "Carina III"):
                golden_meta[did] = {**info, "source_set": "set2.dat"}

    golden_ids = sorted(golden_meta.keys())
    assert len(golden_ids) == 54

    return {
        "n_photons": n_photons,
        "n_obs_93": n_obs_93,
        "exp_93": exp_93,
        "exp_changed_names": exp_changed_names,
        "pmf_3d": pmf_3d,
        "e_bgd_93": e_bgd_93,
        "var_pmf_93": var_pmf_93,
        "std_pmf_93": std_pmf_93,
        "golden_ids": golden_ids,
        "golden_meta": golden_meta,
        "set0": set0,
        "set2": set2,
        "setwum": setwum,
    }


def build_pmf_struct_from_arrays(n_obs_2d, pmf_3d, e_bgd_2d, mask_2d=None):
    """
    Fast vectorized PMF structure for arbitrary subset of (K, 16) bins.
    If mask_2d is provided (bool (K, 16)), False entries are excluded.
    """
    n_k, n_b = n_obs_2d.shape
    max_pmf_n = pmf_3d.shape[2] - 1
    if mask_2d is None:
        mask_2d = np.ones((n_k, n_b), dtype=bool)

    pmf_entries = []
    ov_entries = []
    max_k_needed = 0
    for i in range(n_k):
        for j in range(n_b):
            if not mask_2d[i, j]:
                continue
            flat_idx = i * n_b + j
            no = int(n_obs_2d[i, j])
            if no <= max_pmf_n:
                pmf_entries.append((flat_idx, i, j, no))
                if no > max_k_needed:
                    max_k_needed = no
            else:
                ov_entries.append((flat_idx, no, float(e_bgd_2d[i, j])))

    n_pmf = len(pmf_entries)
    p_bgd_padded = np.zeros((n_pmf, max_k_needed + 1), dtype=np.float64)
    p_emp_nobs = np.zeros(n_pmf, dtype=np.float64)
    p_emp_nobs_m1 = np.zeros(n_pmf, dtype=np.float64)
    pmf_flat_idx = np.zeros(n_pmf, dtype=int)

    for r_idx, (flat_idx, i, j, no) in enumerate(pmf_entries):
        pmf_flat_idx[r_idx] = flat_idx
        probs_0_to_no = pmf_3d[i, j, : no + 1]
        p_bgd_padded[r_idx, : no + 1] = probs_0_to_no[::-1]
        p_emp_nobs[r_idx] = probs_0_to_no[no]
        p_emp_nobs_m1[r_idx] = probs_0_to_no[no - 1] if no > 0 else 0.0

    k_sig_grid = np.arange(max_k_needed + 1, dtype=np.float64).reshape(1, -1)
    gammaln_k = gammaln(k_sig_grid + 1.0)
    ll_null = float(np.sum(np.log(np.maximum(p_emp_nobs, 1e-300))))

    ov_idx = np.array([x[0] for x in ov_entries], dtype=int)
    ov_no = np.array([x[1] for x in ov_entries], dtype=np.float64)
    ov_nb = np.array([x[2] for x in ov_entries], dtype=np.float64)
    if len(ov_idx) > 0:
        ll_null += float(np.sum(ov_no * np.log(np.maximum(ov_nb, 1e-10)) - ov_nb - gammaln(ov_no + 1.0)))

    return {
        "p_bgd_padded": p_bgd_padded,
        "p_emp_nobs": p_emp_nobs,
        "p_emp_nobs_m1": p_emp_nobs_m1,
        "pmf_flat_idx": pmf_flat_idx,
        "k_sig_grid": k_sig_grid,
        "gammaln_k": gammaln_k,
        "ll_null": ll_null,
        "ov_idx": ov_idx,
        "ov_no": ov_no,
        "ov_nb": ov_nb,
        "score_ratio_m1": np.where(p_emp_nobs > 0, p_emp_nobs_m1 / np.maximum(p_emp_nobs, 1e-300) - 1.0, 0.0),
    }


def eval_pmf_ll_fast(struct, mu_sig_flat):
    mu_pmf = np.maximum(mu_sig_flat[struct["pmf_flat_idx"]], 0.0)
    max_mu = float(np.max(mu_pmf)) if len(mu_pmf) > 0 else 0.0
    if max_mu == 0.0:
        return struct["ll_null"]

    k_cut = min(struct["k_sig_grid"].shape[1], int(max_mu + 8.0 * np.sqrt(max(max_mu, 1.0)) + 20))
    mu_col = mu_pmf.reshape(-1, 1)
    # Use np.where for mu == 0 safely
    nz = mu_pmf > 0.0
    ll = 0.0
    if np.any(~nz):
        ll += float(np.sum(np.log(np.maximum(struct["p_emp_nobs"][~nz], 1e-300))))
    if np.any(nz):
        mu_nz = mu_col[nz]
        log_p = struct["k_sig_grid"][:, :k_cut] * np.log(mu_nz) - mu_nz - struct["gammaln_k"][:, :k_cut]
        p_conv = np.sum(struct["p_bgd_padded"][nz, :k_cut] * np.exp(log_p), axis=1)
        ll += float(np.sum(np.log(np.maximum(p_conv, 1e-300))))
    if len(struct["ov_idx"]) > 0:
        mu_ov = np.maximum(struct["ov_nb"] + mu_sig_flat[struct["ov_idx"]], 1e-10)
        ll += float(np.sum(struct["ov_no"] * np.log(mu_ov) - mu_ov - gammaln(struct["ov_no"] + 1.0)))
    return ll


def profile_sv_pmf(struct, mu_u_flat, bounds=(-28.5, -21.5), xatol=0.01):
    """Exact profile TS over sv >= 0 using score-test pre-check."""
    # Concave score test at sv = 0
    score = float(np.sum(mu_u_flat[struct["pmf_flat_idx"]] * struct["score_ratio_m1"]))
    if len(struct["ov_idx"]) > 0:
        score += float(np.sum(mu_u_flat[struct["ov_idx"]] * (struct["ov_no"] / np.maximum(struct["ov_nb"], 1e-10) - 1.0)))
    if score <= 0.0:
        return 0.0, 0.0

    ll_null = struct["ll_null"]
    res = minimize_scalar(
        lambda lsv: -2.0 * (eval_pmf_ll_fast(struct, (10.0 ** lsv) * mu_u_flat) - ll_null),
        bounds=bounds,
        method="bounded",
        options={"xatol": xatol},
    )
    ts = max(0.0, -float(res.fun))
    return ts, float(10.0 ** res.x)


def fit_mass_scan_pmf(struct, exp_2d, j_2d, phi_list, masses, pwave=False, vdisp_2d=None):
    """Scans masses and returns best TS, best_m, best_sv, and 1-sigma range for sv and mass."""
    scale = (vdisp_2d / 100.0) ** 2 if pwave else 1.0
    ts_arr = np.zeros(len(masses), dtype=np.float64)
    sv_arr = np.zeros(len(masses), dtype=np.float64)
    bounds = (-28.5, -20.5) if pwave else (-28.5, -23.5)

    for idx, phi_u in enumerate(phi_list):
        mu_u = (phi_u.reshape(1, -1) * j_2d * exp_2d * scale).ravel()
        ts_arr[idx], sv_arr[idx] = profile_sv_pmf(struct, mu_u, bounds=bounds, xatol=0.01)

    best_i = int(np.argmax(ts_arr))
    max_ts = float(ts_arr[best_i])
    best_m = float(masses[best_i])
    best_sv = float(sv_arr[best_i])

    # 1-sigma range on sv at best_m (Delta TS = 1.0)
    mu_u_best = (phi_list[best_i].reshape(1, -1) * j_2d * exp_2d * scale).ravel()
    ll_best = struct["ll_null"] + 0.5 * max_ts
    lsv_best = np.log10(max(best_sv, 1e-30))

    def delta_ts_at(lsv):
        return 2.0 * (ll_best - eval_pmf_ll_fast(struct, (10.0 ** lsv) * mu_u_best)) - 1.0

    sv_lo, sv_hi = best_sv, best_sv
    if max_ts > 1.0:
        from scipy.optimize import brentq
        try:
            sv_lo = 10.0 ** brentq(delta_ts_at, lsv_best - 1.5, lsv_best)
        except Exception:
            sv_lo = 0.0
        try:
            sv_hi = 10.0 ** brentq(delta_ts_at, lsv_best, lsv_best + 1.5)
        except Exception:
            sv_hi = best_sv * 3.0
    else:
        sv_lo = 0.0

    m_1sig = masses[ts_arr >= max_ts - 1.0]
    m_2sig = masses[ts_arr >= max_ts - 4.0]
    return {
        "max_ts": max_ts,
        "sigma": float(np.sqrt(max_ts)),
        "best_m_chi": best_m,
        "best_sv": best_sv,
        "sv_1sigma_range": [float(sv_lo), float(sv_hi)],
        "mass_1sigma_range": [float(m_1sig[0]), float(m_1sig[-1])] if len(m_1sig) else [best_m, best_m],
        "mass_2sigma_range": [float(m_2sig[0]), float(m_2sig[-1])] if len(m_2sig) else [best_m, best_m],
        "ts_curve": ts_arr.tolist(),
    }


def partial_corr(x, y, covars):
    """Pearson partial correlation of x and y controlling for matrix covars (N, p)."""
    X = np.column_stack([np.ones(len(x)), covars])
    bx, *_ = np.linalg.lstsq(X, x, rcond=None)
    by, *_ = np.linalg.lstsq(X, y, rcond=None)
    rx = x - X @ bx
    ry = y - X @ by
    r, p = pearsonr(rx, ry)
    return float(r), float(p)


def main():
    t_start = time.time()
    print("=" * 88)
    print(" STEP 1: STATISTICAL STRESS-TEST FOR s-wave + MADHATv2 PMF (RAW FILES ONLY)")
    print("=" * 88)

    raw = load_raw_madhat_93()
    g_ids = raw["golden_ids"]
    g_idx = np.array([d - 1 for d in g_ids], dtype=int)
    g_names = [MADHAT_DWARFS[d - 1] for d in g_ids]

    # ------------------------------------------------------------------
    # PART 1: Full 93-dSph raw integrity check
    # ------------------------------------------------------------------
    print("\n[1] 93-dSph Raw Integrity (bin_index & exposure constancy):")
    print(f"  All 93 targets have 16 ordered bins : PASSED")
    print(f"  Exposure variations across 16 bins  : {len(raw['exp_changed_names'])} targets ({raw['exp_changed_names']})")

    # Precompute z_PMF (93, 16) and dwarf-level z_dwarf (93,)
    z_bin_93 = (raw["n_obs_93"] - raw["e_bgd_93"]) / raw["std_pmf_93"]
    w_93 = raw["std_pmf_93"] / np.sqrt(np.sum(raw["var_pmf_93"], axis=1, keepdims=True))
    z_dwarf_93 = np.sum(w_93 * z_bin_93, axis=1)

    z_bin_54 = z_bin_93[g_idx]
    z_dwarf_54 = z_dwarf_93[g_idx]
    w_54 = w_93[g_idx]

    b_54 = np.array([DWARF_COORDINATES[n]["b"] for n in g_names])
    dec_54 = np.array([DWARF_COORDINATES[n]["dec"] for n in g_names])
    logJ_54 = np.array([raw["golden_meta"][d]["log10_J"] for d in g_ids])
    dJp_54 = np.array([raw["golden_meta"][d]["dJ_plus"] for d in g_ids])
    dJm_54 = np.array([raw["golden_meta"][d]["dJ_minus"] for d in g_ids])
    j_54 = (10.0 ** logJ_54).reshape(-1, 1)
    exp_54 = raw["exp_93"][g_idx]
    nobs_54 = raw["n_obs_93"][g_idx]
    ebgd_54 = raw["e_bgd_93"][g_idx]
    std_54 = raw["std_pmf_93"][g_idx]
    pmf_54 = raw["pmf_3d"][g_idx]

    # ------------------------------------------------------------------
    # PART 2: Energy-bin correlation & chi2/dof (1.122 -> 2.694) diagnosis
    # ------------------------------------------------------------------
    print("\n[2] Energy-Bin Correlation & chi2/dof (1.122 -> 2.694) Diagnosis:")
    mask_bpos_54 = b_54 > 0
    mask_neg19_54 = z_dwarf_54 < 0
    print(f"  Sample sizes: 54 Golden={len(z_bin_54)}, b>0={int(np.sum(mask_bpos_54))}, 19-neg={int(np.sum(mask_neg19_54))}, 93 All=93")

    corr_results = {}
    for label, Zmat in [
        ("54_Golden", z_bin_54),
        ("b_pos_23", z_bin_54[mask_bpos_54]),
        ("neg_19", z_bin_54[mask_neg19_54]),
        ("93_All", z_bin_93),
    ]:
        R_p = np.corrcoef(Zmat, rowvar=False)
        R_s, _ = spearmanr(Zmat, axis=0)
        off_p_16 = float((np.sum(R_p) - np.trace(R_p)) / (16 * 15))
        off_p_8 = float((np.sum(R_p[:8, :8]) - np.trace(R_p[:8, :8])) / (8 * 7))
        off_s_16 = float((np.sum(R_s) - np.trace(R_s)) / (16 * 15))
        off_s_8 = float((np.sum(R_s[:8, :8]) - np.trace(R_s[:8, :8])) / (8 * 7))
        corr_results[label] = {
            "n": int(len(Zmat)),
            "pearson_16x16": R_p.tolist(),
            "spearman_16x16": R_s.tolist(),
            "mean_offdiag_pearson_1_8": off_p_8,
            "mean_offdiag_pearson_1_16": off_p_16,
            "mean_offdiag_spearman_1_8": off_s_8,
            "mean_offdiag_spearman_1_16": off_s_16,
        }
        print(
            f"  {label:<12} (n={len(Zmat):2d}): mean off-diag Pearson [1-8]={off_p_8:+.3f}, [1-16]={off_p_16:+.3f} | "
            f"Spearman [1-8]={off_s_8:+.3f}, [1-16]={off_s_16:+.3f}"
        )

    # Variance decomposition of z_dwarf into diag vs offdiag
    cov_54 = np.cov(z_bin_54, rowvar=False, ddof=1)
    cov_bpos = np.cov(z_bin_54[mask_bpos_54], rowvar=False, ddof=1)
    cov_neg19 = np.cov(z_bin_54[mask_neg19_54], rowvar=False, ddof=1)
    # Using average weight vector or per-dwarf decomposition
    diag_terms = np.array([np.sum((w_54[i] ** 2) * np.diag(cov_54)) for i in range(54)])
    tot_terms = np.array([float(w_54[i] @ cov_54 @ w_54[i]) for i in range(54)])
    offdiag_terms = tot_terms - diag_terms
    emp_var_zdwarf = float(np.var(z_dwarf_54, ddof=1))
    emp_chi2dof_zdwarf = float(np.mean(z_dwarf_54 ** 2))
    print(
        f"  z_dwarf variance decomposition (54 Golden): emp Var(z_dwarf)={emp_var_zdwarf:.3f}, "
        f"mean(w^T Sigma w)={np.mean(tot_terms):.3f} = diag({np.mean(diag_terms):.3f}) + offdiag({np.mean(offdiag_terms):.3f})"
    )

    # Mass grid: 36 log-spaced masses 10 - 400 GeV (including 64 GeV explicitly or fine grid)
    spec = pinn_model.load_spectrum_model("dmbb")
    masses_36 = np.geomspace(10.0, 400.0, 36)
    phi_36 = [pinn_model.get_theoretical_dm_flux(float(m), 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)[0] for m in masses_36]

    # (2a) Free background scaling alpha_i >= 0 per galaxy with Gaussian prior sigma_alpha in {0.05, 0.10, 0.15, inf}
    # Evaluated using Gaussian-PMF likelihood: L_i(alpha_i, sv) = -0.5 * sum_j ((N_obs,ij - alpha_i E_bgd_ij - sv mu_u,ij)^2 / Var_PMF_ij) - 0.5*((alpha_i - 1)/sigma_alpha)^2
    # Note: closed-form quadratic profile over alpha_i >= 0 for each target i!
    print("\n[2a] s-wave with Per-Galaxy Background Scaling alpha_i >= 0 (PMF-Variance Likelihood):")
    var_54 = raw["var_pmf_93"][g_idx]
    alpha_results = {}
    for sig_a_label, sig_a in [("0.05", 0.05), ("0.10", 0.10), ("0.15", 0.15), ("free(inf)", np.inf)]:
        prior_prec = 0.0 if np.isinf(sig_a) else 1.0 / (sig_a ** 2)
        # Precompute H0 chi2(alpha_i)
        a0_num = np.sum(nobs_54 * ebgd_54 / var_54, axis=1) + prior_prec
        a0_den = np.sum((ebgd_54 ** 2) / var_54, axis=1) + prior_prec
        alpha_h0 = np.maximum(0.0, a0_num / a0_den)
        chi2_h0 = float(np.sum(((nobs_54 - alpha_h0[:, None] * ebgd_54) ** 2) / var_54)) + float(
            prior_prec * np.sum((alpha_h0 - 1.0) ** 2)
        )

        best_ts_a, best_m_a, best_sv_a = 0.0, 0.0, 0.0
        for m_val, phi_u in zip(masses_36, phi_36):
            mu_u = phi_u.reshape(1, -1) * j_54 * exp_54

            def neg_ts_alpha(lsv):
                sv = 10.0 ** lsv
                res_obs = nobs_54 - sv * mu_u
                a_num = np.sum(res_obs * ebgd_54 / var_54, axis=1) + prior_prec
                a_hat = np.maximum(0.0, a_num / a0_den)
                chi2_h1 = float(np.sum(((res_obs - a_hat[:, None] * ebgd_54) ** 2) / var_54)) + float(
                    prior_prec * np.sum((a_hat - 1.0) ** 2)
                )
                return chi2_h1 - chi2_h0

            res_opt = minimize_scalar(neg_ts_alpha, bounds=(-28.5, -23.5), method="bounded", options={"xatol": 0.01})
            ts_val = max(0.0, -float(res_opt.fun))
            if ts_val > best_ts_a:
                best_ts_a, best_m_a, best_sv_a = ts_val, float(m_val), float(10.0 ** res_opt.x)

        # Also check fixed alpha_i = 1.0 in same PMF-var likelihood for direct comparison
        alpha_results[sig_a_label] = {
            "ts": best_ts_a, "sigma": float(np.sqrt(best_ts_a)), "m_chi": best_m_a, "sv": best_sv_a,
            "alpha_h0_mean": float(np.mean(alpha_h0)), "alpha_h0_std": float(np.std(alpha_h0)),
        }
        print(f"  sigma_alpha = {sig_a_label:<9} -> TS = {best_ts_a:6.2f} ({np.sqrt(best_ts_a):4.2f}sig), m_chi = {best_m_a:6.2f} GeV, <sv> = {best_sv_a:.3e}")

    # Fixed alpha=1 PMF-var reference
    chi2_h0_fixed = float(np.sum(((nobs_54 - ebgd_54) ** 2) / var_54))
    best_ts_f1 = 0.0
    for m_val, phi_u in zip(masses_36, phi_36):
        mu_u = phi_u.reshape(1, -1) * j_54 * exp_54
        res_opt = minimize_scalar(
            lambda lsv: float(np.sum(((nobs_54 - ebgd_54 - (10.0 ** lsv) * mu_u) ** 2) / var_54)) - chi2_h0_fixed,
            bounds=(-28.5, -23.5), method="bounded", options={"xatol": 0.01}
        )
        best_ts_f1 = max(best_ts_f1, max(0.0, -float(res_opt.fun)))
    print(f"  (Ref: alpha_i=1 fixed PMF-Var -> TS = {best_ts_f1:6.2f} ({np.sqrt(best_ts_f1):4.2f}sig))")

    # (2b) H1(J * exp) vs H0_bgd (uniform delta * E[bgd] and power-law A * E^-gamma) in PMF likelihood
    struct54 = build_pmf_struct_from_arrays(nobs_54, pmf_54, ebgd_54)
    fit54_pmf = fit_mass_scan_pmf(struct54, exp_54, j_54, phi_36, masses_36, pwave=False)

    # H0_bgd uniform fractional boost: mu_s = delta * E[bgd]
    res_uni = minimize_scalar(
        lambda ld: -2.0 * (eval_pmf_ll_fast(struct54, ((10.0 ** ld) * ebgd_54).ravel()) - struct54["ll_null"]),
        bounds=(-5.0, 0.5), method="bounded", options={"xatol": 0.005}
    )
    ts_h0_uni = max(0.0, -float(res_uni.fun))
    delta_uni = float(10.0 ** res_uni.x)

    # H0_bgd power-law: mu_s_ij = A * exp_ij * int_{E_low}^{E_high} E^{-gamma} dE
    e_c = ENERGY_BIN_CENTER_8BPD
    e_w = ENERGY_BIN_WIDTH_8BPD
    best_ts_pl, best_gam_pl, best_A_pl = 0.0, 2.0, 0.0
    for gam in np.linspace(1.2, 3.5, 24):
        spec_pl = (e_c ** (-gam)) * e_w
        mu_pl_u = (spec_pl.reshape(1, -1) * exp_54).ravel()
        res_pl = minimize_scalar(
            lambda lA: -2.0 * (eval_pmf_ll_fast(struct54, (10.0 ** lA) * mu_pl_u) - struct54["ll_null"]),
            bounds=(-18.0, -8.0), method="bounded", options={"xatol": 0.02}
        )
        t_v = max(0.0, -float(res_pl.fun))
        if t_v > best_ts_pl:
            best_ts_pl, best_gam_pl, best_A_pl = t_v, float(gam), float(10.0 ** res_pl.x)

    print("\n[2b] H1(J*exp, bbbar) vs H0_bgd Models (Exact PMF Likelihood):")
    print(f"  H1 (s-wave bbbar, J*exp)      : TS = {fit54_pmf['max_ts']:6.2f} ({fit54_pmf['sigma']:.2f}sig), m_chi = {fit54_pmf['best_m_chi']:.2f} GeV")
    print(f"  H0_bgd (uniform delta*E[bgd]) : TS = {ts_h0_uni:6.2f} ({np.sqrt(ts_h0_uni):.2f}sig), delta = {delta_uni:.4f} | DeltaTS(H1-H0) = {fit54_pmf['max_ts']-ts_h0_uni:+.2f}")
    print(f"  H0_bgd (power-law A*E^-gamma) : TS = {best_ts_pl:6.2f} ({np.sqrt(best_ts_pl):.2f}sig), gamma = {best_gam_pl:.2f} | DeltaTS(H1-H0) = {fit54_pmf['max_ts']-best_ts_pl:+.2f}")

    # (2c) Mahalanobis TS using cov_bpos and cov_neg19 + TS/phi
    print("\n[2c] Mahalanobis TS (with Cov from b>0 and 19-neg) & Dispersion-Scaled TS/phi:")
    maha_results = {}
    for cov_name, C_mat in [("cov_bpos_23", cov_bpos), ("cov_neg19", cov_neg19)]:
        # Light ridge only if singular (19 >= 16 so invertible, check cond)
        C_inv = np.linalg.inv(C_mat)
        best_ts_m, best_m_m, best_sv_m = 0.0, 0.0, 0.0
        for m_val, phi_u in zip(masses_36, phi_36):
            T_mat = (phi_u.reshape(1, -1) * j_54 * exp_54) / std_54  # (54, 16)
            num = float(np.sum(np.einsum("ij,jk,ik->i", T_mat, C_inv, z_bin_54)))
            den = float(np.sum(np.einsum("ij,jk,ik->i", T_mat, C_inv, T_mat)))
            sv_hat = max(0.0, num / den) if den > 0 else 0.0
            ts_m = (max(0.0, num) ** 2) / den if den > 0 else 0.0
            if ts_m > best_ts_m:
                best_ts_m, best_m_m, best_sv_m = ts_m, float(m_val), float(sv_hat)
        maha_results[cov_name] = {"ts": best_ts_m, "sigma": float(np.sqrt(best_ts_m)), "m_chi": best_m_m, "sv": best_sv_m}
        print(f"  Mahalanobis ({cov_name:<11}): TS = {best_ts_m:6.2f} ({np.sqrt(best_ts_m):4.2f}sig), m_chi = {best_m_m:6.2f} GeV, <sv> = {best_sv_m:.3e}")

    ts_over_phi_emp = fit54_pmf["max_ts"] / emp_chi2dof_zdwarf
    ts_over_phi_bin = fit54_pmf["max_ts"] / float(np.mean(z_bin_54 ** 2))
    print(f"  TS_PMF / phi_dwarf (phi={emp_chi2dof_zdwarf:.3f}): TS_corr = {ts_over_phi_emp:6.2f} ({np.sqrt(ts_over_phi_emp):4.2f}sig)")
    print(f"  TS_PMF / phi_bin   (phi={np.mean(z_bin_54**2):.3f}): TS_corr = {ts_over_phi_bin:6.2f} ({np.sqrt(ts_over_phi_bin):4.2f}sig)")

    # ------------------------------------------------------------------
    # PART 3: Hemispheres, Partial Correlation & Outliers
    # ------------------------------------------------------------------
    print("\n[3] Hemisphere Splits, Partial Correlations & Outliers:")
    hemi_results = {}
    for h_label, h_mask in [("b>0", b_54 > 0), ("b<0", b_54 < 0), ("dec>0", dec_54 > 0), ("dec<0", dec_54 < 0)]:
        st_h = build_pmf_struct_from_arrays(nobs_54[h_mask], pmf_54[h_mask], ebgd_54[h_mask])
        f_h = fit_mass_scan_pmf(st_h, exp_54[h_mask], j_54[h_mask], phi_36, masses_36, pwave=False)
        r_zj, p_zj = pearsonr(z_dwarf_54[h_mask], logJ_54[h_mask])
        exc_h = np.sum(nobs_54[h_mask] - ebgd_54[h_mask], axis=1)
        jexp_h = (j_54[h_mask, 0] * exp_54[h_mask, 0])
        r_ej, p_ej = pearsonr(exc_h, jexp_h)
        hemi_results[h_label] = {
            **{k: f_h[k] for k in ["max_ts", "sigma", "best_m_chi", "best_sv", "sv_1sigma_range"]},
            "n": int(np.sum(h_mask)),
            "corr_z_log10J": [float(r_zj), float(p_zj)],
            "corr_excess_Jexp": [float(r_ej), float(p_ej)],
        }
        print(
            f"  {h_label:<6} (n={int(np.sum(h_mask)):2d}): TS={f_h['max_ts']:5.2f} ({f_h['sigma']:.2f}sig), "
            f"m_chi={f_h['best_m_chi']:6.2f}, <sv>={f_h['best_sv']:.2e} [{f_h['sv_1sigma_range'][0]:.2e}, {f_h['sv_1sigma_range'][1]:.2e}] | "
            f"r(z,logJ)={r_zj:+.3f}(p={p_zj:.3g}), r(exc,J*exp)={r_ej:+.3f}(p={p_ej:.3g})"
        )

    dts_hemi = hemi_results["b>0"]["max_ts"] + hemi_results["b<0"]["max_ts"] - fit54_pmf["max_ts"]
    p_hemi = float(chi2.sf(max(0.0, dts_hemi), df=1))
    t_welch, p_welch = ttest_ind(z_dwarf_54[b_54 > 0], z_dwarf_54[b_54 < 0], equal_var=False)
    u_mw, p_mw = mannwhitneyu(z_dwarf_54[b_54 > 0], z_dwarf_54[b_54 < 0], alternative="two-sided")
    r_part, p_part = partial_corr(z_dwarf_54, logJ_54, np.column_stack([np.sign(b_54), exp_54[:, 0], np.abs(b_54)]))
    print(f"  DeltaTS_hemi (b>0 + b<0 - 54) = {dts_hemi:+.2f} (p = {p_hemi:.4f})")
    print(f"  z_PMF (b>0 vs b<0): Welch t = {t_welch:+.3f} (p = {p_welch:.4f}) | Mann-Whitney U = {u_mw:.1f} (p = {p_mw:.4f})")
    print(f"  Partial corr(z_PMF, log10_J | sign(b), exp, |b|): r = {r_part:+.3f} (p = {p_part:.4f})")

    # All 16 bins of Fornax
    fornax_i = g_names.index("Fornax")
    print("\n  Fornax (all 16 bins):")
    fornax_bins = []
    for j in range(16):
        no = int(nobs_54[fornax_i, j])
        eb = float(ebgd_54[fornax_i, j])
        sd = float(std_54[fornax_i, j])
        zb = float(z_bin_54[fornax_i, j])
        fornax_bins.append({"bin": j + 1, "E_GeV": float(ENERGY_BIN_CENTER_8BPD[j]), "N_obs": no, "E_bgd": eb, "std_PMF": sd, "z_PMF": zb})
        print(f"    Bin {j+1:2d} ({ENERGY_BIN_CENTER_8BPD[j]:6.2f} GeV): N_obs={no:3d}, E[bgd]={eb:6.2f}, std_PMF={sd:5.2f}, z_PMF={zb:+6.2f}")

    # Every bin in 54 Golden with |z_PMF| > 3
    extreme_bins_54 = []
    print("\n  All bins in 54 Golden with |z_PMF| > 3.0:")
    for i, nm in enumerate(g_names):
        for j in range(16):
            zb = float(z_bin_54[i, j])
            if abs(zb) > 3.0:
                row = {"target": nm, "bin": j + 1, "E_GeV": float(ENERGY_BIN_CENTER_8BPD[j]), "N_obs": int(nobs_54[i, j]), "E_bgd": float(ebgd_54[i, j]), "std_PMF": float(std_54[i, j]), "z_PMF": zb}
                extreme_bins_54.append(row)
                print(f"    {nm:<18} Bin {j+1:2d} ({row['E_GeV']:6.2f} GeV): N_obs={row['N_obs']:3d}, E[bgd]={row['E_bgd']:6.2f}, z_PMF={zb:+6.2f}")

    # Top 10 targets by z_PMF^2 outside 54 Golden
    out_ids = [d for d in range(1, 94) if d not in g_ids]
    tot_chi2_93 = float(np.sum(z_dwarf_93 ** 2))
    tot_chi2_out = float(np.sum(z_dwarf_93[[d - 1 for d in out_ids]] ** 2))
    out_rows = []
    for d in out_ids:
        i = d - 1
        nm = MADHAT_DWARFS[i]
        src = "set0wumiii" if d in raw["setwum"] else ("set2" if d in raw["set2"] else "unmeasured")
        lj = raw["setwum"][d]["log10_J"] if d in raw["setwum"] else (raw["set2"][d]["log10_J"] if d in raw["set2"] else None)
        z_v = float(z_dwarf_93[i])
        out_rows.append({
            "id": d, "name": nm, "b_deg": DWARF_COORDINATES[nm]["b"], "dec_deg": DWARF_COORDINATES[nm]["dec"],
            "log10_J": lj, "source_set": src,
            "N_obs": int(np.sum(raw["n_obs_93"][i])), "E_bgd": float(np.sum(raw["e_bgd_93"][i])),
            "z": z_v, "z2": z_v ** 2, "share_of_out39_chi2_pct": 100.0 * (z_v ** 2) / tot_chi2_out,
        })
    top10_out = sorted(out_rows, key=lambda r: r["z2"], reverse=True)[:10]
    print(f"\n  Top 10 Targets by z_PMF^2 Outside 54 Golden (out39 sum z^2 = {tot_chi2_out:.2f}, all93 sum z^2 = {tot_chi2_93:.2f}):")
    for r in top10_out:
        lj_s = f"{r['log10_J']:5.2f}" if r["log10_J"] is not None else " None"
        print(f"    ID={r['id']:2d} {r['name']:<15} b={r['b_deg']:+6.1f} dec={r['dec_deg']:+6.1f} logJ={lj_s} src={r['source_set']:<10} N={r['N_obs']:4d} E={r['E_bgd']:6.1f} z={r['z']:+6.2f} z2={r['z2']:6.1f} ({r['share_of_out39_chi2_pct']:4.1f}%)")

    # ------------------------------------------------------------------
    # PART 4: Sample Sensitivity & Fair p-wave Comparison
    # ------------------------------------------------------------------
    print("\n[4] Sample Sensitivity (s-wave PMF + 1000-MC J-factor) & p-wave Comparison:")
    rng = np.random.default_rng(42)

    def run_subset_full(label, sub_mask, mask_2d=None, pwave=False, n_mc=1000):
        idx_sub = np.where(sub_mask)[0]
        n_sub = len(idx_sub)
        nobs_s = nobs_54[idx_sub]
        pmf_s = pmf_54[idx_sub]
        ebgd_s = ebgd_54[idx_sub]
        exp_s = exp_54[idx_sub]
        j_s = j_54[idx_sub]
        vd_s = get_vdisp_array([g_names[k] for k in idx_sub]).reshape(-1, 1)
        m2d = mask_2d[idx_sub] if mask_2d is not None else None
        st_s = build_pmf_struct_from_arrays(nobs_s, pmf_s, ebgd_s, mask_2d=m2d)
        f_s = fit_mass_scan_pmf(st_s, exp_s, j_s, phi_36, masses_36, pwave=pwave, vdisp_2d=vd_s)

        # 1000-MC J-factor at best_m_chi
        best_mi = int(np.argmin(np.abs(masses_36 - f_s["best_m_chi"])))
        phi_b = phi_36[best_mi]
        scale = (vd_s / 100.0) ** 2 if pwave else 1.0
        lj_c = logJ_54[idx_sub].reshape(-1, 1)
        djp_s = dJp_54[idx_sub].reshape(-1, 1)
        djm_s = dJm_54[idx_sub].reshape(-1, 1)
        mc_ts = np.zeros(n_mc, dtype=np.float64)
        bounds_mc = (-28.5, -20.5) if pwave else (-28.5, -23.5)
        for it in range(n_mc):
            z_mc = rng.normal(0.0, 1.0, size=(n_sub, 1))
            j_mc = 10.0 ** (lj_c + np.where(z_mc >= 0.0, z_mc * djp_s, z_mc * djm_s))
            mu_u_mc = (phi_b.reshape(1, -1) * j_mc * exp_s * scale).ravel()
            mc_ts[it], _ = profile_sv_pmf(st_s, mu_u_mc, bounds=bounds_mc, xatol=0.03)
        mc_sig = np.sqrt(mc_ts)
        res_dict = {
            "n": n_sub,
            "ts": f_s["max_ts"],
            "sigma": f_s["sigma"],
            "best_m_chi": f_s["best_m_chi"],
            "best_sv": f_s["best_sv"],
            "sv_1sigma_range": f_s["sv_1sigma_range"],
            "mc_median_sigma": float(np.median(mc_sig)),
            "mc_ci68_sigma": [float(np.percentile(mc_sig, 16)), float(np.percentile(mc_sig, 84))],
            "mc_p_ge_5sigma": float(np.mean(mc_sig >= 5.0)),
        }
        print(
            f"  {label:<32} (n={n_sub:2d}): TS={res_dict['ts']:5.2f} ({res_dict['sigma']:.2f}sig) | "
            f"m={res_dict['best_m_chi']:6.2f} | sv={res_dict['best_sv']:.2e} [{res_dict['sv_1sigma_range'][0]:.2e},{res_dict['sv_1sigma_range'][1]:.2e}] | "
            f"MCmed={res_dict['mc_median_sigma']:.2f}sig [{res_dict['mc_ci68_sigma'][0]:.2f},{res_dict['mc_ci68_sigma'][1]:.2f}], P>=5={res_dict['mc_p_ge_5sigma']*100:4.1f}%"
        )
        return res_dict

    not_dJ06 = ~((np.abs(dJp_54 - 0.60) < 1e-6) & (np.abs(dJm_54 - 0.60) < 1e-6))
    is_set0 = np.array([raw["golden_meta"][d]["source_set"] == "set0.dat" for d in g_ids])
    mask_no_fbin2 = np.ones((54, 16), dtype=bool)
    mask_no_fbin2[fornax_i, 1] = False
    high_lat_mask = np.array([
        abs(DWARF_COORDINATES[n]["b"]) >= 30.0
        and min(
            _angular_sep_deg(DWARF_COORDINATES[n]["ra"], DWARF_COORDINATES[n]["dec"], *LMC_CENTER_RA_DEC),
            _angular_sep_deg(DWARF_COORDINATES[n]["ra"], DWARF_COORDINATES[n]["dec"], *SMC_CENTER_RA_DEC),
        ) >= 20.0
        for n in g_names
    ])

    sens_results = {}
    sens_results["54_Golden"] = run_subset_full("54 Golden (s-wave)", np.ones(54, dtype=bool))
    sens_results["53_set0_no_Segue2"] = run_subset_full("53 set0 (no Segue 2)", is_set0)
    sens_results["35_no_dJ06"] = run_subset_full("35 no dJ=+/-0.6", not_dJ06)
    sens_results["34_set0_no_dJ06"] = run_subset_full("34 set0 & no dJ=+/-0.6", is_set0 & not_dJ06)
    sens_results["54_no_Fornax_bin2"] = run_subset_full("54 Excl. Fornax bin 2", np.ones(54, dtype=bool), mask_2d=mask_no_fbin2)
    sens_results["53_no_Fornax"] = run_subset_full("53 Excl. Fornax", np.array([n != "Fornax" for n in g_names]))
    sens_results["53_no_HydrusI"] = run_subset_full("53 Excl. Hydrus I", np.array([n != "Hydrus I" for n in g_names]))
    sens_results["53_no_UMaII"] = run_subset_full("53 Excl. UMa II", np.array([n != "Ursa Major II" for n in g_names]))
    sens_results["51_no_top3"] = run_subset_full("51 Excl. UMaII+HorI+Sculp", np.array([n not in ("Ursa Major II", "Horologium I", "Sculptor") for n in g_names]))
    sens_results["HighLat_all"] = run_subset_full("High-Lat (|b|>=30, MC>=20)", high_lat_mask)
    sens_results["HighLat_no_HydI"] = run_subset_full("High-Lat Excl. Hydrus I", high_lat_mask & np.array([n != "Hydrus I" for n in g_names]))
    sens_results["54_pwave"] = run_subset_full("54 Golden (p-wave)", np.ones(54, dtype=bool), pwave=True)
    sens_results["51_no_top3_pwave"] = run_subset_full("51 Excl. top3 (p-wave)", np.array([n not in ("Ursa Major II", "Horologium I", "Sculptor") for n in g_names]), pwave=True)

    # ------------------------------------------------------------------
    # PART 5: LEE (N_pseudo = 1000, 36 masses 10-400 GeV)
    # ------------------------------------------------------------------
    print("\n[5] Empirical LEE (N_pseudo = 1000, 36 log masses 10-400 GeV):")
    n_pseudo = 1000
    obs_ts_54 = fit54_pmf["max_ts"]
    p_local_obs = float(0.5 * chi2.sf(obs_ts_54, df=1))

    # 5a. LEE_indep from pmf_probabilities
    cdfs_54 = np.cumsum(pmf_54, axis=2)
    cdfs_54 /= cdfs_54[:, :, -1:]
    max_ts_indep = np.zeros(n_pseudo, dtype=np.float64)
    for ip in range(n_pseudo):
        u = rng.random((54, 16))
        sim_nobs = np.zeros((54, 16), dtype=int)
        for i in range(54):
            for j in range(16):
                sim_nobs[i, j] = int(np.searchsorted(cdfs_54[i, j], u[i, j]))
        st_sim = build_pmf_struct_from_arrays(sim_nobs, pmf_54, ebgd_54)
        best_t = 0.0
        for phi_u in phi_36:
            mu_u = (phi_u.reshape(1, -1) * j_54 * exp_54).ravel()
            t_v, _ = profile_sv_pmf(st_sim, mu_u, bounds=(-28.5, -23.5), xatol=0.05)
            if t_v > best_t:
                best_t = t_v
        max_ts_indep[ip] = best_t

    # 5b. LEE_corr: (i) Wild bootstrap (flipping residual sign per galaxy) & (ii) Gaussian copula (cov_bpos, cov_neg19)
    # Center z_bin_54 around 0 for null-correlation wild bootstrap
    z_centered = z_bin_54 - np.mean(z_bin_54, axis=0, keepdims=True)
    # Precompute T_all (36, 54, 16)
    T_36 = np.array([(phi_u.reshape(1, -1) * j_54 * exp_54) / std_54 for phi_u in phi_36])  # (36, 54, 16)

    def eval_lee_gaussian_matrix(Z_sim_all, C_inv):
        # Z_sim_all: (N_pseudo, 54, 16), T_36: (36, 54, 16)
        # num[ip, m] = sum_i (T[m,i]^T C_inv Z[ip,i])
        # den[m] = sum_i (T[m,i]^T C_inv T[m,i])
        TC = np.einsum("mij,jk->mik", T_36, C_inv)  # (36, 54, 16)
        den = np.sum(TC * T_36, axis=(1, 2))  # (36,)
        num = np.einsum("mik,pik->pm", TC, Z_sim_all)  # (N_pseudo, 36)
        ts_pm = (np.maximum(0.0, num) ** 2) / den.reshape(1, -1)
        return np.max(ts_pm, axis=1)

    # Wild bootstrap
    signs = rng.choice([-1.0, 1.0], size=(n_pseudo, 54, 1))
    Z_wild = signs * z_centered[None, :, :]
    max_ts_wild = eval_lee_gaussian_matrix(Z_wild, np.eye(16))

    # Gaussian copula with cov_bpos and cov_neg19
    L_bpos = np.linalg.cholesky(cov_bpos)
    Z_cop_bpos = rng.normal(0.0, 1.0, size=(n_pseudo, 54, 16)) @ L_bpos.T
    max_ts_cop_bpos = eval_lee_gaussian_matrix(Z_cop_bpos, np.linalg.inv(cov_bpos))

    L_neg19 = np.linalg.cholesky(cov_neg19)
    Z_cop_neg19 = rng.normal(0.0, 1.0, size=(n_pseudo, 54, 16)) @ L_neg19.T
    max_ts_cop_neg19 = eval_lee_gaussian_matrix(Z_cop_neg19, np.linalg.inv(cov_neg19))

    def summarize_lee(name, max_ts_arr, obs_ts_val):
        p_loc = float(0.5 * chi2.sf(obs_ts_val, df=1))
        # Calibrate N_trials at TS >= 9 (or TS >= 4 if sparse)
        k9 = int(np.sum(max_ts_arr >= 9.0))
        k4 = int(np.sum(max_ts_arr >= 4.0))
        p_emp_9, err_9 = k9 / n_pseudo, np.sqrt(max(k9, 1)) / n_pseudo
        p_emp_4, err_4 = k4 / n_pseudo, np.sqrt(max(k4, 1)) / n_pseudo
        p_loc_9 = float(0.5 * chi2.sf(9.0, df=1))
        p_loc_4 = float(0.5 * chi2.sf(4.0, df=1))
        nt_9, nt_9_err = p_emp_9 / p_loc_9, err_9 / p_loc_9
        nt_4, nt_4_err = p_emp_4 / p_loc_4, err_4 / p_loc_4
        nt_use = nt_9 if k9 >= 5 else nt_4
        nt_err_use = nt_9_err if k9 >= 5 else nt_4_err
        p_glob = min(1.0, nt_use * p_loc)
        g_sig = float(norm.isf(p_glob)) if p_glob > 0 else np.inf
        k_obs = int(np.sum(max_ts_arr >= obs_ts_val))
        print(
            f"  {name:<22}: mean={np.mean(max_ts_arr):.2f}, p95={np.percentile(max_ts_arr,95):.2f}, max={np.max(max_ts_arr):.2f} | "
            f"N_trials(>=4)={nt_4:.2f}+/-{nt_4_err:.2f}, N_trials(>=9)={nt_9:.2f}+/-{nt_9_err:.2f} | "
            f"obs_TS={obs_ts_val:.2f}, p_loc={p_loc:.2e}, p_glob={p_glob:.2e}, global_sig={g_sig:.2f}sig (k_obs={k_obs}/1000)"
        )
        return {
            "mean_max_ts": float(np.mean(max_ts_arr)),
            "p95_max_ts": float(np.percentile(max_ts_arr, 95)),
            "max_max_ts": float(np.max(max_ts_arr)),
            "k_ge_4": k4, "n_trials_ge_4": float(nt_4), "n_trials_ge_4_err": float(nt_4_err),
            "k_ge_9": k9, "n_trials_ge_9": float(nt_9), "n_trials_ge_9_err": float(nt_9_err),
            "obs_ts": float(obs_ts_val), "p_local": p_loc, "p_global": float(p_glob),
            "global_sig": g_sig, "k_ge_obs": k_obs,
        }

    lee_results = {
        "LEE_indep": summarize_lee("LEE_indep (PMF)", max_ts_indep, fit54_pmf["max_ts"]),
        "LEE_wild_bootstrap": summarize_lee("LEE_wild_bootstrap", max_ts_wild, best_ts_f1),
        "LEE_copula_bpos": summarize_lee("LEE_copula (b>0)", max_ts_cop_bpos, maha_results["cov_bpos_23"]["ts"]),
        "LEE_copula_neg19": summarize_lee("LEE_copula (19-neg)", max_ts_cop_neg19, maha_results["cov_neg19"]["ts"]),
        "mass_1sigma_range_54": fit54_pmf["mass_1sigma_range"],
        "mass_2sigma_range_54": fit54_pmf["mass_2sigma_range"],
    }
    print(f"  Full 54-dSph mass interval: 1sigma = {fit54_pmf['mass_1sigma_range']} GeV, 2sigma = {fit54_pmf['mass_2sigma_range']} GeV")

    # ------------------------------------------------------------------
    # PART 6: Automated Verdict [A / B / C]
    # ------------------------------------------------------------------
    min_post_corr = min(
        alpha_results["0.10"]["sigma"],
        alpha_results["0.15"]["sigma"],
        maha_results["cov_bpos_23"]["sigma"],
        maha_results["cov_neg19"]["sigma"],
        np.sqrt(ts_over_phi_emp),
        lee_results["LEE_copula_bpos"]["global_sig"],
        lee_results["LEE_copula_neg19"]["global_sig"],
    )
    sig_35 = sens_results["35_no_dJ06"]["sigma"]
    sig_34 = sens_results["34_set0_no_dJ06"]["sigma"]
    sig_bpos = hemi_results["b>0"]["sigma"]
    rz_bpos = hemi_results["b>0"]["corr_z_log10J"][0]
    rz_bneg = hemi_results["b<0"]["corr_z_log10J"][0]
    delta_h1_h0 = min(fit54_pmf["max_ts"] - ts_h0_uni, fit54_pmf["max_ts"] - best_ts_pl)

    if (
        min_post_corr > 3.5
        and sig_bpos > 0 and rz_bpos > 0 and rz_bneg > 0 and p_hemi > 0.05
        and sig_35 > 3.0 and sig_34 > 3.0 and delta_h1_h0 > 0
    ):
        verdict = "[A — صمود قوي]"
    elif (
        alpha_results["free(inf)"]["sigma"] < 2.0
        or delta_h1_h0 < 4.0
        or lee_results["LEE_copula_bpos"]["global_sig"] < 2.0
        or sig_35 < 2.0
        or sig_34 < 2.0
    ):
        verdict = "[C — انهيار / Limits & Method]"
    else:
        verdict = "[B — تراجع / Hint]"

    print(f"\n[6] AUTOMATED VERDICT: {verdict}")
    print(
        f"  (min_post_corr={min_post_corr:.2f}sig, sig_35={sig_35:.2f}sig, sig_34={sig_34:.2f}sig, "
        f"b>0={sig_bpos:.2f}sig, r_J(b>0)={rz_bpos:+.3f}, p_hemi={p_hemi:.4f}, DeltaTS(H1-H0_bgd)={delta_h1_h0:+.2f})"
    )

    payload = {
        "runtime_seconds": round(time.time() - t_start, 2),
        "part1_raw_93_integrity": {"n_targets": 93, "exp_changed_names": raw["exp_changed_names"]},
        "part2_correlation_and_models": {
            "correlations": corr_results,
            "z_dwarf_variance_decomp": {
                "emp_var_zdwarf": emp_var_zdwarf,
                "emp_chi2_dof_zdwarf": emp_chi2dof_zdwarf,
                "mean_diag": float(np.mean(diag_terms)),
                "mean_offdiag": float(np.mean(offdiag_terms)),
                "mean_total": float(np.mean(tot_terms)),
            },
            "alpha_i_scaling": alpha_results,
            "alpha_fixed1_pmf_var_ts": best_ts_f1,
            "h1_vs_h0_bgd": {
                "h1_pmf": fit54_pmf,
                "h0_uniform": {"ts": ts_h0_uni, "delta": delta_uni},
                "h0_powerlaw": {"ts": best_ts_pl, "gamma": best_gam_pl, "A": best_A_pl},
            },
            "mahalanobis": maha_results,
            "ts_over_phi_dwarf": {"phi": emp_chi2dof_zdwarf, "ts_corr": ts_over_phi_emp, "sigma_corr": float(np.sqrt(ts_over_phi_emp))},
            "ts_over_phi_bin": {"phi": float(np.mean(z_bin_54 ** 2)), "ts_corr": ts_over_phi_bin, "sigma_corr": float(np.sqrt(ts_over_phi_bin))},
        },
        "part3_hemispheres_and_outliers": {
            "hemispheres": hemi_results,
            "delta_ts_hemi": float(dts_hemi),
            "p_hemi": p_hemi,
            "welch_t_b": [float(t_welch), float(p_welch)],
            "mann_whitney_b": [float(u_mw), float(p_mw)],
            "partial_corr_z_log10J": [r_part, p_part],
            "fornax_16_bins": fornax_bins,
            "extreme_bins_54_gt3sig": extreme_bins_54,
            "top10_outside_54": top10_out,
        },
        "part4_sample_sensitivity": sens_results,
        "part5_lee_1000": lee_results,
        "part6_verdict": verdict,
    }

    with open("step1_swave_stress_test.json", "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    print(f"\nSaved raw JSON to step1_swave_stress_test.json in {payload['runtime_seconds']}s.")


if __name__ == "__main__":
    main()

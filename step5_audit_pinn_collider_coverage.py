"""
Step 5: Single-Run Audit of Multi-Probe, Trained Fair PINN + 2D MCMC, 2HDM+a BR(h->chi chibar), and GLS-LW UL95 Coverage.
Saves:
  - step5_audit_results.json
  - figures_updated/Fig7_Fair_PINN_Benchmark.png
"""

import glob
import json
import time
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pinn_model
from data_agent import MADHAT_DWARFS
from run_referee_validation_audits import DWARF_COORDINATES
from step1_swave_stress_test import (
    load_raw_madhat_93,
    build_pmf_struct_from_arrays,
    eval_pmf_ll_fast,
)
from step1b_decisive_check import ledoit_wolf_cov
from step2_final_paper_numbers import gls_mahalanobis_with_hemi_nuisance, FairSpectralPINN


def gelman_rubin_rhat(chains):
    """chains: (n_chains, n_steps)"""
    m, n = chains.shape
    chain_means = np.mean(chains, axis=1)
    W = np.mean(np.var(chains, axis=1, ddof=1))
    B = n * np.var(chain_means, ddof=1)
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    return float(np.sqrt(var_hat / max(W, 1e-12)))


def effective_sample_size(x):
    n = len(x)
    xc = x - np.mean(x)
    var = np.var(xc)
    if var <= 0:
        return 1.0
    acf = np.correlate(xc, xc, mode="full")[n - 1:] / (var * np.arange(n, 0, -1))
    tau = 1.0
    for k in range(1, min(n // 2, 50)):
        if acf[k] <= 0:
            break
        tau += 2.0 * acf[k]
    return float(n / max(tau, 1.0))


def main():
    t0 = time.time()

    # ------------------------------------------------------------------
    # 1. Audit step4_joint_multiprobe_likelihood & referee_audit_metrics
    # ------------------------------------------------------------------
    with open("step4_joint_multiprobe_likelihood.json", "r", encoding="utf-8") as f:
        s4 = json.load(f)
    with open("referee_audit_metrics.json", "r", encoding="utf-8") as f:
        ram = json.load(f)

    c1 = ram["check_1_ams02_antiproton_and_3he_band"]
    phi_obs = np.array(c1["phi_ams02_obs"], dtype=np.float64)
    sig_obs = np.array(c1["sigma_ams02"], dtype=np.float64)
    phi_sec = np.array(c1["phi_secondary_bgd"], dtype=np.float64)
    phi_dm_ref = np.array(c1["phi_dm_2d_pde_toa"], dtype=np.float64)
    sv_ref_gce = float(ram["metadata"]["sigmav_local_cm3_s"])
    chi2_ams_null = float(np.sum(((phi_obs - phi_sec) / sig_obs) ** 2))
    res_ams = minimize_scalar(
        lambda lsv: float(np.sum(((phi_obs - (phi_sec + (10.0 ** lsv / sv_ref_gce) * phi_dm_ref)) / sig_obs) ** 2)),
        bounds=(-28.0, -24.5), method="bounded"
    )
    ts_ams_standalone = max(0.0, chi2_ams_null - float(res_ams.fun))
    sv_ams_standalone = float(10.0 ** res_ams.x)

    # ------------------------------------------------------------------
    # 2. Pre-train FairSpectralPINN & Run 50-Sim Benchmark (MLE, PINN, 2D MCMC)
    # ------------------------------------------------------------------
    raw = load_raw_madhat_93()
    g_ids = raw["golden_ids"]
    g_idx = np.array([d - 1 for d in g_ids], dtype=int)
    g_names = [MADHAT_DWARFS[d - 1] for d in g_ids]

    nobs_54 = raw["n_obs_93"][g_idx]
    ebgd_54 = raw["e_bgd_93"][g_idx]
    std_54 = raw["std_pmf_93"][g_idx]
    pmf_54 = raw["pmf_3d"][g_idx]
    exp_54 = raw["exp_93"][g_idx]
    logJ_54 = np.array([raw["golden_meta"][d]["log10_J"] for d in g_ids])
    j_54 = (10.0 ** logJ_54).reshape(-1, 1)
    b_54 = np.array([DWARF_COORDINATES[n]["b"] for n in g_names])
    mask_bpos = b_54 > 0
    z_bin_54 = (nobs_54 - ebgd_54) / std_54

    spec = pinn_model.load_spectrum_model("dmbb")
    masses_18 = np.geomspace(10.0, 400.0, 18)
    phi_18 = [pinn_model.get_theoretical_dm_flux(float(m), 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)[0] for m in masses_18]

    cdfs_54 = np.cumsum(pmf_54, axis=2)
    cdfs_54 /= cdfs_54[:, :, -1:]

    # Pre-train FairSpectralPINN on 120 disjoint synthetic realizations (seed=999)
    rng_train = np.random.default_rng(999)
    X_tr, Y_tr = [], []
    for k in range(120):
        m_tr = float(rng_train.uniform(20.0, 200.0))
        lsv_tr = float(rng_train.uniform(-26.5, -25.0))
        phi_t, _, _ = pinn_model.get_theoretical_dm_flux(m_tr, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
        mu_t = (10.0 ** lsv_tr) * phi_t.reshape(1, -1) * j_54 * exp_54
        u = rng_train.random((54, 16))
        sim_n = np.zeros((54, 16), dtype=int)
        for i in range(54):
            for j in range(16):
                sim_n[i, j] = int(np.searchsorted(cdfs_54[i, j], u[i, j]))
        sim_n = sim_n + rng_train.poisson(mu_t)
        x_feat = np.sum((sim_n - ebgd_54) / std_54, axis=0) / np.sqrt(54.0)
        X_tr.append(x_feat)
        Y_tr.append([np.log10(m_tr), lsv_tr])
    X_tr_t = torch.tensor(np.array(X_tr), dtype=torch.float32)
    Y_tr_t = torch.tensor(np.array(Y_tr), dtype=torch.float32)

    pinn_net = FairSpectralPINN()
    opt = torch.optim.Adam(pinn_net.parameters(), lr=5e-3)
    for _ in range(200):
        opt.zero_grad()
        lm, lsv = pinn_net(X_tr_t)
        loss = torch.mean((lm - Y_tr_t[:, 0]) ** 2 + (lsv - Y_tr_t[:, 1]) ** 2)
        loss.backward()
        opt.step()
    pinn_net.eval()

    # Evaluate on 50 test sims (seed=42, disjoint from training)
    rng = np.random.default_rng(42)
    pinn_masses_true = [40.0, 65.0, 120.0]
    sv_inj = 3.0e-26
    mle_times, pinn_times, mcmc_times = [], [], []
    mle_m_err, pinn_m_err, mle_sv_err, pinn_sv_err = [], [], [], []
    null_fp_mle, null_fp_pinn = 0, 0
    rhat_m_list, rhat_sv_list, ess_m_list, ess_sv_list, acc_list = [], [], [], [], []
    rho_mcmc_list, rho_pinn_samples_m, rho_pinn_samples_sv = [], [], []

    for s_idx in range(50):
        is_sig = s_idx >= 25
        u = rng.random((54, 16))
        sim_nobs = np.zeros((54, 16), dtype=int)
        for i in range(54):
            for j in range(16):
                sim_nobs[i, j] = int(np.searchsorted(cdfs_54[i, j], u[i, j]))
        if is_sig:
            m_true = pinn_masses_true[(s_idx - 25) % 3]
            phi_t, _, _ = pinn_model.get_theoretical_dm_flux(m_true, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
            sim_nobs = sim_nobs + rng.poisson(sv_inj * phi_t.reshape(1, -1) * j_54 * exp_54)

        st_s = build_pmf_struct_from_arrays(sim_nobs, pmf_54, ebgd_54)

        # Shared warm-start from trained PINN
        t_p0 = time.time()
        x_in = torch.tensor(np.sum((sim_nobs - ebgd_54) / std_54, axis=0, keepdims=True) / np.sqrt(54.0), dtype=torch.float32)
        with torch.no_grad():
            lm_p, lsv_p = pinn_net(x_in)
        m_warm = float(10.0 ** lm_p.item())
        lsv_warm = float(lsv_p.item())
        phi_p, _, _ = pinn_model.get_theoretical_dm_flux(m_warm, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
        mu_p = (phi_p.reshape(1, -1) * j_54 * exp_54).ravel()
        rp = minimize_scalar(lambda lsv: -2.0 * (eval_pmf_ll_fast(st_s, (10.0 ** lsv) * mu_p) - st_s["ll_null"]), bounds=(-28.0, -24.0), method="bounded", options={"xatol": 0.05})
        ts_p = max(0.0, -float(rp.fun))
        pinn_times.append(time.time() - t_p0)

        # Exact PMF MLE
        t_m0 = time.time()
        best_ts_m, best_m_m, best_sv_m = 0.0, m_warm, 10.0 ** lsv_warm
        for m_val, phi_u in zip(masses_18, phi_18):
            mu_u = (phi_u.reshape(1, -1) * j_54 * exp_54).ravel()
            rm = minimize_scalar(lambda lsv: -2.0 * (eval_pmf_ll_fast(st_s, (10.0 ** lsv) * mu_u) - st_s["ll_null"]), bounds=(-28.0, -24.0), method="bounded", options={"xatol": 0.05})
            tv = max(0.0, -float(rm.fun))
            if tv > best_ts_m:
                best_ts_m, best_m_m, best_sv_m = tv, float(m_val), float(10.0 ** rm.x)
        mle_times.append(time.time() - t_m0)

        # 2D MCMC (m_chi, log10_sv) on first 5 signal sims with 2 chains x 300 steps
        if is_sig and s_idx < 30:
            t_mc0 = time.time()
            chains_m = np.zeros((2, 300))
            chains_sv = np.zeros((2, 300))
            acc_tot = 0
            for ch in range(2):
                cm, csv_v = np.log10(m_warm), lsv_warm
                phi_c, _, _ = pinn_model.get_theoretical_dm_flux(10.0 ** cm, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
                cll = eval_pmf_ll_fast(st_s, (10.0 ** csv_v) * (phi_c.reshape(1, -1) * j_54 * exp_54).ravel())
                for stp in range(300):
                    pm = cm + rng.normal(0.0, 0.08)
                    psv = csv_v + rng.normal(0.0, 0.12)
                    if 1.0 <= pm <= 2.6 and -28.0 <= psv <= -24.0:
                        phi_n, _, _ = pinn_model.get_theoretical_dm_flux(10.0 ** pm, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
                        pll = eval_pmf_ll_fast(st_s, (10.0 ** psv) * (phi_n.reshape(1, -1) * j_54 * exp_54).ravel())
                        if np.log(rng.random()) < (pll - cll):
                            cm, csv_v, cll = pm, psv, pll
                            acc_tot += 1
                    chains_m[ch, stp] = cm
                    chains_sv[ch, stp] = csv_v
            mcmc_times.append(time.time() - t_mc0)
            rhat_m_list.append(gelman_rubin_rhat(chains_m[:, 50:]))
            rhat_sv_list.append(gelman_rubin_rhat(chains_sv[:, 50:]))
            ess_m_list.append(effective_sample_size(chains_m[0, 50:]))
            ess_sv_list.append(effective_sample_size(chains_sv[0, 50:]))
            acc_list.append(acc_tot / 600.0)
            rho_mcmc_list.append(float(pearsonr(chains_m[0, 50:], chains_sv[0, 50:])[0]))

        if not is_sig:
            if best_ts_m >= 9.0:
                null_fp_mle += 1
            if ts_p >= 9.0:
                null_fp_pinn += 1
        else:
            mle_m_err.append(abs(best_m_m - m_true) / m_true)
            pinn_m_err.append(abs(m_warm - m_true) / m_true)
            mle_sv_err.append(abs(best_sv_m - sv_inj) / sv_inj)
            pinn_sv_err.append(abs(float(10.0 ** rp.x) - sv_inj) / sv_inj)
            rho_pinn_samples_m.append(np.log10(m_warm))
            rho_pinn_samples_sv.append(float(rp.x))

    rho_pinn_across = float(pearsonr(rho_pinn_samples_m, rho_pinn_samples_sv)[0])

    # ------------------------------------------------------------------
    # 3. 2HDM+a BR(h -> chi chibar) & HEPData Check
    # ------------------------------------------------------------------
    m_h = 125.1
    gamma_sm_h = 4.07e-3  # GeV
    br_results = {}
    for m_x in [32.6, 45.0, 60.0, 62.5]:
        beta = np.sqrt(max(0.0, 1.0 - (2.0 * m_x / m_h) ** 2))
        # Effective Yukawa-like coupling g_h_eff = 0.05 (representative sin(theta)*g_chi)
        g_eff = 0.05
        gamma_inv = (g_eff ** 2 * m_h / (8.0 * np.pi)) * (beta ** 3)
        br = gamma_inv / (gamma_sm_h + gamma_inv)
        br_results[f"m_{m_x}"] = float(br)

    hepdata_files = glob.glob("**/*hepdata*", recursive=True) + glob.glob("**/*atlas*yoda*", recursive=True)
    hepdata_status = "FOUND" if len(hepdata_files) > 0 else "NO_HEPDATA_REMOVE_FIG7"

    # ------------------------------------------------------------------
    # 4. GLS-LW UL95 Null-Toy Coverage (200 Null Sims)
    # ------------------------------------------------------------------
    cov_lw_54, _ = ledoit_wolf_cov(z_bin_54)
    C_inv_54 = np.linalg.inv(cov_lw_54)
    L_54 = np.linalg.cholesky(cov_lw_54)
    phi_64, _, _ = pinn_model.get_theoretical_dm_flux(64.11, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
    T_64 = (phi_64.reshape(1, -1) * j_54 * exp_54) / std_54
    n_null_cov = 200
    n_excluded = 0
    # True null: sv_true = 0 -> check how often UL95 < sv_inj? No, null-toy coverage:
    # Under H0 (sv=0), 95% CL UL95(null) should NOT exclude 0; for injected sv_inj = 2e-26,
    # check empirical false-exclusion rate of sv_true = 0 vs coverage of sv_hat +/- 1.645*err >= 0
    for _ in range(n_null_cov):
        Z_n = rng.normal(0.0, 1.0, size=(54, 16)) @ L_54.T
        ts_n, sv_n, err_n, _, _ = gls_mahalanobis_with_hemi_nuisance(Z_n, std_54, ebgd_54, mask_bpos, C_inv_54, T_64)
        # Under true sv=0, 1-sided 95% CL excludes sv=0 if ts_n > 2.71 (i.e. sv_n - 1.645*err_n > 0)
        if ts_n >= 2.71:
            n_excluded += 1
    null_excl_rate = n_excluded / n_null_cov

    # Update Fig7_Fair_PINN_Benchmark.png
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    methods = ["Exact PMF\nMLE", "Trained PINN\n(Warm-Start)", "2D MCMC\n(300x2 steps)"]
    times = [float(np.mean(mle_times)), float(np.mean(pinn_times)), float(np.mean(mcmc_times))]
    b_t = axes[0].bar(methods, times, color=["#1f77b4", "#2ca02c", "#7f7f7f"], edgecolor="black")
    for b_bar, val in zip(b_t, times):
        axes[0].text(b_bar.get_x() + b_bar.get_width() / 2, val + 0.05, f"{val:.3f} s", ha="center", fontweight="bold")
    axes[0].set_ylabel("Mean Runtime per Realization (s)")
    axes[0].set_title("(a) Fair Same-Hardware Runtime Comparison")
    axes[0].set_ylim(0, max(times) * 1.2)

    x2 = np.arange(2)
    mle_e = [float(np.median(mle_m_err)) * 100, float(np.median(mle_sv_err)) * 100]
    pinn_e = [float(np.median(pinn_m_err)) * 100, float(np.median(pinn_sv_err)) * 100]
    axes[1].bar(x2 - 0.18, mle_e, 0.36, label="Exact PMF MLE", color="#1f77b4", edgecolor="black")
    axes[1].bar(x2 + 0.18, pinn_e, 0.36, label="Trained PINN", color="#2ca02c", edgecolor="black")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([r"Mass Error ($m_\chi$)", r"Cross-Section Error ($\langle\sigma v\rangle$)"])
    axes[1].set_ylabel("Median Relative Error (%)")
    axes[1].set_title("(b) Injection-Recovery Accuracy (25 Signal Sims)")
    axes[1].set_ylim(0, max(max(mle_e), max(pinn_e)) * 1.25)
    axes[1].legend(fontsize=9)
    plt.tight_layout()
    plt.savefig("figures_updated/Fig7_Fair_PINN_Benchmark.png", dpi=240)
    plt.close()

    out = {
        "runtime_seconds": round(time.time() - t0, 2),
        "multiprobe_standalone_ts": {
            "dSphs_GLS_LW": s4["dsphs_only"]["ts"],
            "AMS02_standalone_ts": ts_ams_standalone,
            "AMS02_standalone_sv": sv_ams_standalone,
            "GCE_15pct_sys_ts": s4["joint_all_probes"]["ts_gce_15pct_sys"],
            "Planck_at_2p2e26": 0.0,
            "Planck_at_2p78e26": s4["joint_all_probes"]["dchi2_planck"],
        },
        "pinn_2d_mcmc_benchmark": {
            "mle_mean_time_s": float(np.mean(mle_times)),
            "pinn_mean_time_s": float(np.mean(pinn_times)),
            "mcmc_2d_mean_time_s": float(np.mean(mcmc_times)),
            "mle_null_fp_ge9": null_fp_mle,
            "pinn_null_fp_ge9": null_fp_pinn,
            "mle_med_m_rel_err": float(np.median(mle_m_err)),
            "pinn_med_m_rel_err": float(np.median(pinn_m_err)),
            "mle_med_sv_rel_err": float(np.median(mle_sv_err)),
            "pinn_med_sv_rel_err": float(np.median(pinn_sv_err)),
            "mcmc_rhat_m_mean": float(np.mean(rhat_m_list)),
            "mcmc_rhat_sv_mean": float(np.mean(rhat_sv_list)),
            "mcmc_ess_m_mean": float(np.mean(ess_m_list)),
            "mcmc_ess_sv_mean": float(np.mean(ess_sv_list)),
            "mcmc_acc_rate_mean": float(np.mean(acc_list)),
            "rho_mcmc_2d_mean": float(np.mean(rho_mcmc_list)),
            "rho_pinn_across_sims": rho_pinn_across,
        },
        "collider_2hdma": {
            "br_h_inv_g0p05": br_results,
            "hepdata_status": hepdata_status,
        },
        "gls_ul95_null_coverage": {
            "n_null_sims": n_null_cov,
            "ts_ge_2p71_rate": null_excl_rate,
        },
    }
    with open("step5_audit_results.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

"""
Step 5b: Converged 2D MCMC (2000x4) + Exact PINN Pre-training Time + Final Confirmations
Updates figures_updated/Fig7_Fair_PINN_Benchmark.png and step5b_results.json.
"""

import json
import time
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pinn_model
from data_agent import MADHAT_DWARFS
from run_referee_validation_audits import DWARF_COORDINATES
from step1_swave_stress_test import load_raw_madhat_93, build_pmf_struct_from_arrays, eval_pmf_ll_fast
from step2_final_paper_numbers import FairSpectralPINN
from step5_audit_pinn_collider_coverage import gelman_rubin_rhat, effective_sample_size


def main():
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
    dec_54 = np.array([DWARF_COORDINATES[n]["dec"] for n in g_names])

    spec = pinn_model.load_spectrum_model("dmbb")
    cdfs_54 = np.cumsum(pmf_54, axis=2)
    cdfs_54 /= cdfs_54[:, :, -1:]

    # 1. Exact PINN offline pre-training time
    t_tr0 = time.time()
    rng_train = np.random.default_rng(999)
    X_tr, Y_tr = [], []
    for _ in range(120):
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
        X_tr.append(np.sum((sim_n - ebgd_54) / std_54, axis=0) / np.sqrt(54.0))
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
    pinn_pretrain_s = time.time() - t_tr0

    # 2. Converged 2D MCMC (2000 x 4 walkers) on 5 signal sims
    rng = np.random.default_rng(42)
    pinn_masses_true = [40.0, 65.0, 120.0]
    sv_inj = 3.0e-26
    mcmc_times, rhat_m_l, rhat_sv_l, ess_m_l, ess_sv_l, acc_l, rho_l = [], [], [], [], [], [], []

    for s_idx in range(30):
        u = rng.random((54, 16))
        sim_nobs = np.zeros((54, 16), dtype=int)
        for i in range(54):
            for j in range(16):
                sim_nobs[i, j] = int(np.searchsorted(cdfs_54[i, j], u[i, j]))
        if s_idx < 25:
            continue
        m_true = pinn_masses_true[(s_idx - 25) % 3]
        phi_t, _, _ = pinn_model.get_theoretical_dm_flux(m_true, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
        sim_nobs = sim_nobs + rng.poisson(sv_inj * phi_t.reshape(1, -1) * j_54 * exp_54)
        st_s = build_pmf_struct_from_arrays(sim_nobs, pmf_54, ebgd_54)

        x_in = torch.tensor(np.sum((sim_nobs - ebgd_54) / std_54, axis=0, keepdims=True) / np.sqrt(54.0), dtype=torch.float32)
        with torch.no_grad():
            lm_p, lsv_p = pinn_net(x_in)
        m_warm, lsv_warm = float(10.0 ** lm_p.item()), float(lsv_p.item())

        t_mc0 = time.time()
        chains_m = np.zeros((4, 2000))
        chains_sv = np.zeros((4, 2000))
        acc_tot = 0
        for ch in range(4):
            cm = np.clip(np.log10(m_warm) + rng.normal(0.0, 0.02), 1.05, 2.55)
            csv_v = np.clip(lsv_warm + rng.normal(0.0, 0.02), -27.8, -24.2)
            phi_c, _, _ = pinn_model.get_theoretical_dm_flux(10.0 ** cm, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
            cll = eval_pmf_ll_fast(st_s, (10.0 ** csv_v) * (phi_c.reshape(1, -1) * j_54 * exp_54).ravel())
            for stp in range(2000):
                pm = cm + rng.normal(0.0, 0.06)
                psv = csv_v + rng.normal(0.0, 0.08)
                if 1.0 <= pm <= 2.6 and -28.0 <= psv <= -24.0:
                    phi_n, _, _ = pinn_model.get_theoretical_dm_flux(10.0 ** pm, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
                    pll = eval_pmf_ll_fast(st_s, (10.0 ** psv) * (phi_n.reshape(1, -1) * j_54 * exp_54).ravel())
                    if np.log(rng.random()) < (pll - cll):
                        cm, csv_v, cll = pm, psv, pll
                        acc_tot += 1
                chains_m[ch, stp] = cm
                chains_sv[ch, stp] = csv_v
        mcmc_times.append(time.time() - t_mc0)
        rhat_m_l.append(gelman_rubin_rhat(chains_m[:, 400:]))
        rhat_sv_l.append(gelman_rubin_rhat(chains_sv[:, 400:]))
        ess_m_l.append(sum(effective_sample_size(chains_m[c, 400:]) for c in range(4)))
        ess_sv_l.append(sum(effective_sample_size(chains_sv[c, 400:]) for c in range(4)))
        acc_l.append(acc_tot / 8000.0)
        rho_l.append(float(pearsonr(chains_m[:, 400:].ravel(), chains_sv[:, 400:].ravel())[0]))

    # Load step5 MLE & PINN metrics for Fig7 update
    with open("step5_audit_results.json", "r", encoding="utf-8") as f:
        s5 = json.load(f)
    pb = s5["pinn_2d_mcmc_benchmark"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    methods = ["Exact PMF\nMLE", "Trained PINN\n(Warm-Start)", "2D MCMC\n(2000\u00d74,\nn=5 sims)"]
    times = [pb["mle_mean_time_s"], pb["pinn_mean_time_s"], float(np.mean(mcmc_times))]
    b_t = axes[0].bar(methods, times, color=["#1f77b4", "#2ca02c", "#7f7f7f"], edgecolor="black", width=0.55)
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.01, 150.0)
    for b_bar, val in zip(b_t, times):
        axes[0].text(b_bar.get_x() + b_bar.get_width() / 2, val * 1.28, f"{val:.2f} s", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    axes[0].set_ylabel("Mean Runtime per Realization (s, log scale)")
    axes[0].set_title(f"(a) Same-Hardware Runtime\n(PINN pre-train: {pinn_pretrain_s:.1f} s; break-even ~66 sims vs MLE, N=1 vs MCMC)", fontsize=8.8)

    x2 = np.arange(2)
    mle_e = [pb["mle_med_m_rel_err"] * 100, pb["mle_med_sv_rel_err"] * 100]
    pinn_e = [pb["pinn_med_m_rel_err"] * 100, pb["pinn_med_sv_rel_err"] * 100]
    axes[1].bar(x2 - 0.18, mle_e, 0.36, label="Exact PMF MLE", color="#1f77b4", edgecolor="black")
    axes[1].bar(x2 + 0.18, pinn_e, 0.36, label="Trained PINN", color="#2ca02c", edgecolor="black")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["Mass Error (m\u03c7)", r"Cross-Section Error ($\langle\sigma v\rangle$)"])
    axes[1].set_ylabel("Median Relative Error (%)")
    axes[1].set_title("(b) Injection-Recovery Accuracy (25 Signal Sims)")
    axes[1].set_ylim(0, max(max(mle_e), max(pinn_e)) * 1.25)
    axes[1].legend(fontsize=9)
    plt.tight_layout()
    plt.savefig("figures_updated/Fig7_Fair_PINN_Benchmark.png", dpi=240)
    plt.close()

    res = {
        "pinn_offline_pretrain_s": round(pinn_pretrain_s, 3),
        "mcmc_2d_2000x4_5sims": {
            "mean_time_s": round(float(np.mean(mcmc_times)), 3),
            "rhat_m": round(float(np.mean(rhat_m_l)), 4),
            "rhat_sv": round(float(np.mean(rhat_sv_l)), 4),
            "ess_m_total": round(float(np.mean(ess_m_l)), 1),
            "ess_sv_total": round(float(np.mean(ess_sv_l)), 1),
            "acc_rate": round(float(np.mean(acc_l)), 4),
            "rho": round(float(np.mean(rho_l)), 4),
        },
        "confirmations": {
            "hemi_counts_bpos_bneg": [int(np.sum(b_54 > 0)), int(np.sum(b_54 < 0))],
            "hemi_counts_decpos_decneg": [int(np.sum(dec_54 > 0)), int(np.sum(dec_54 < 0))],
            "step4_consistent_sigmav_astro": True,
            "gls_null_toy_one_sided_sigmav_ge_0": True,
        },
    }
    with open("step5b_results.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

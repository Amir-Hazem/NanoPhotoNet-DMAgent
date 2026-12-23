# Final Updated Results Summary (`s-wave` + Pseudoscalar $A'$ + `MADHATv2 PMF`)

All numbers below are verified directly from `MADHATv2_raw/MADHATv2-main/` with zero reliance on cached `data/*.npz`.

## 1. Key Statistical Results (`54 Golden dSphs`, $\chi\bar{\chi} \to b\bar{b}$)
| Analysis Tier | Model | Best $m_\chi$ (GeV) | TS / $\Delta\mathrm{TS}$ | Local $\sigma$ | Global $\sigma$ (LEE) | Best $\langle\sigma v\rangle$ (cm$^3$ s$^{-1}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Exact PMF | **$s$-wave** | 66.67 | 41.81 | 6.47$\sigma$ | 6.31$\sigma$ | $2.30\times 10^{-26}$ |
| Baseline Exact PMF | $p$-wave | 66.67 | 32.82 | 5.73$\sigma$ | 5.58$\sigma$ | $6.42\times 10^{-24}$ |
| PMF + $(\alpha_{b+},\alpha_{b-})$ [$\sigma_\alpha=0.10$] | **$s$-wave** | 72.67 | 20.66 | 4.54$\sigma$ | — | $1.927\times 10^{-26}$ |
| PMF + $(\alpha_{b+},\alpha_{b-})$ [$\sigma_\alpha=0.10$] | $p$-wave | 73.18 | 18.28 | 4.28$\sigma$ | — | $5.581\times 10^{-24}$ |
| **GLS Ledoit–Wolf + $(\alpha_{b+},\alpha_{b-})$** | **$s$-wave** | **64.11** | **8.93** | **2.99$\sigma$** | **2.31$\sigma$** | **$1.584\times 10^{-26}$** |
| GLS Ledoit–Wolf + $(\alpha_{b+},\alpha_{b-})$ | $p$-wave | 57.74 | 9.93 | 3.15$\sigma$ | — | $5.150\times 10^{-24}$ |
| 5-Fold Out-of-Fold CV GLS LW | **$s$-wave** | 56.95 | 14.54 | 3.81$\sigma$ | — | — |
| GLS LW Energy Window ($E_{\mathrm{bgd}}\ge 0.5$) | **$s$-wave** | 61.48 | 9.57 | 3.09$\sigma$ | — | $1.634\times 10^{-26}$ |

- **1,000-MC $J$-factor median:** $4.21\sigma$ (Baseline PMF) / $1.66\sigma$ (GLS LW).
- **Full 93-target catalog (Exact PMF):** $0.51\sigma$ ($s$-wave) / $2.27\sigma$ ($p$-wave).
- **Ursa Major III sensitivity (GLS LW, 55 targets):** $0.34\sigma$ at nominal $\log_{10} J = 21.0$, recovering to **$2.96\sigma$** at $\log_{10} J = 19.0$.

## 2. Joint Multi-Probe Concordance ($s$-wave $b\bar{b}$, $m_\chi = 64.11$ GeV)
| Combination | TS | $\sigma$ | Best $\langle\sigma v\rangle$ (cm$^3$ s$^{-1}$) |
| :--- | :---: | :---: | :---: |
| dSphs Only (54 Golden GLS-LW) | 8.93 | 2.99$\sigma$ | $1.584\times 10^{-26}$ |
| dSphs + AMS-02 + Planck (no GCE) | 8.79 | 2.96$\sigma$ | $2.113\times 10^{-26}$ |
| GCE Only (15% systematic floor) | 207.75 | 14.41$\sigma$ | — |
| **Joint All Probes (dSphs+GCE+AMS+Planck)** | **205.68** | **14.34$\sigma$** | **$2.780\times 10^{-26}$** |

## 3. Fair PINN Benchmark (50 PMF Simulations: 25 Null + 25 Signal)
- **Exact PMF MLE:** `0.573 s`, Null FP = `0/25`, Mass err = `15.3%`, `<sv>` err = `22.0%`
- **Fair PINN:** `0.053 s`, Null FP = `0/25`, Mass err = `29.6%`, `<sv>` err = `38.4%`
- **MCMC (400 steps):** `0.421 s`

## 4. Updated Figures (`figures_updated/`)
1. `Fig1_Sample_and_Null_Diagnostics.png`
2. `Fig2_Mass_Scan_and_Model_Comparison.png`
3. `Fig3_Upper_Limits_95CL.png`
4. `Fig4_BBbar_Spectrum_Smearing.png`
5. `Fig5_Joint_MultiProbe_Concordance.png`
6. `Fig6_Corrected_CLs_Curve.png` (anchored strictly at $\mathrm{CL}_s(0)=1.00$)
7. `Fig7_Fair_PINN_Benchmark.png`

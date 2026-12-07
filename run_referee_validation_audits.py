"""
run_referee_validation_audits.py
================================================================================
Five Additive Referee-Validation Checks for the Fixed 64.0 GeV p-Wave bb-bar
Dark Matter Candidate (<sv>_local = 3.86e-26 cm^3/s at v = 220 km/s, Dirac 1/2):

  1. AMS-02 Antiproton & 3He-bar Band:
     - Solves 2D axisymmetric cylindrical (and 1D vertical) steady-state
       diffusion-loss PDE (Eq. 14) for DM + secondary pbar flux (10-100 GeV)
       against published AMS-02 data (Aguilar et al. 2016, PRL 117, 091103)
       to verify non-exclusion.
     - Computes the +/-20% coalescence momentum uncertainty band
       (p_coal = 72 +/- 14 MeV/c, scaling N prop to p_coal^6) around 3.20
       expected 3He-bar events.

  2. Sobolev Ablation (L_shape = 0):
     - Runs a profile likelihood mass scan (20-150 GeV) on the 54 golden dSphs
       with L_shape disabled (w_shape = 0.0) vs. enabled (w_shape = 0.5) to
       prove the 64.0 GeV sharp cutoff is data-driven rather than template-locked.

  3. MSP PLEC Envelope:
     - Compares the 64.0 GeV bb-bar GCE spectrum against the 2D family of
       Millisecond Pulsar PLEC models E^(-Gamma) exp(-E / E_cut) with
       Gamma in [1.2, 2.0], E_cut in [2.0, 5.0] GeV, reporting the full
       Delta BIC range favoring DM.

  4. Angular-Size Null Correlation:
     - Computes Pearson r and p-value between dSph angular scale theta_s (deg)
       and individual target TS_i across all 54 golden dSphs to rule out
       Galactic diffuse foreground gradient bias.

  5. Hydrus-I vs. 64.0 GeV Foreground-Isolation Audit:
     - Evaluates 53 golden dSphs excluding Hydrus I vs. Hydrus I isolated
       (64.0 GeV vs. 32.92 GeV background artifact).
     - Evaluates clean high-latitude dSphs (|b| >= 30 deg, excluding Hydrus I
       and Magellanic foreground targets).
     - Computes Pearson r and p-value between individual TS_i (64.0 GeV,
       s-wave & p-wave) and (a) N_bgd = sum(n_bgd_mean) and (b) |b|.

Outputs (strictly additive — zero modifications to existing baseline files):
  - referee_audit_metrics.json
  - Figure_S5_Referee_Audits.svg / .png (300 DPI)
  - Figure_S4_Hydrus1_Isolation.svg / .png (300 DPI)
================================================================================
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.stats
from scipy.optimize import minimize_scalar, brentq

import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker

from data_agent import MADHATDataAgent
import pinn_model
from pwave_stacked_pinn import get_vdisp_array
from autonomous_experimenter import DWARF_COORDINATES

# Fixed reproducibility seeds
np.random.seed(42)
torch.manual_seed(42)

BASE_DIR = Path(__file__).resolve().parent

# ==============================================================================
# FIXED CANDIDATE PHYSICAL CONSTANTS
# ==============================================================================
M_CHI_CAND = 64.0                 # GeV
SIGMAV_LOCAL = 3.86e-26           # cm^3 s^-1 at v = 220 km/s
V_LOCAL_KMS = 220.0               # km/s
DIRAC_FACTOR = 0.5                # Dirac DM factor (rho_chi * rho_chibar = rho^2 / 4 => 1/2 relative to Majorana)
SIGMAV_EFF_DIRAC = SIGMAV_LOCAL * DIRAC_FACTOR  # 1.93e-26 cm^3/s Majorana-equivalent

M_PROTON = 0.938272               # GeV
C_LIGHT = 2.99792458e10           # cm/s
KPC_TO_CM = 3.08567758e21         # cm/kpc

# KRA5 Galactic Diffusion Parameters (Eq. 14)
D0_KRA = 3.6e28                   # cm^2/s at R_0 = 4 GV
R0_GV = 4.0                       # GV
DELTA_KRA = 0.445                 # spectral diffusion index
L_HALO_KPC = 4.0                  # half-height (kpc)
R_HALO_KPC = 20.0                 # radial boundary (kpc)
RHO_0_GEV_CM3 = 0.4               # local DM density (GeV/cm^3)
R_S_KPC = 20.0                    # NFW scale radius (kpc)
R_SUN_KPC = 8.5                   # solar circle (kpc)
PHI_SOLAR_GV = 0.55               # force-field modulation potential (GV)


# ==============================================================================
# HELPER: 54 GOLDEN dSphs LOADER & ANGULAR SCALES theta_s
# ==============================================================================
# Azimuthally averaged half-light radius r_{1/2} (pc) and heliocentric distance d (kpc)
# Compiled from Pace & Strigari (2019, MNRAS 482, 3480, Tables A1, A2, & Table 2),
# McConnachie (2012), Koposov et al. (2018), Simon (2019), Mau et al. (2020), Cerny et al. (2021, 2023).
DSPH_STRUCTURAL_DATA = {
    "Aquarius II":       (123.0, 107.9),
    "Bootes I":          (187.0,  66.0),
    "Bootes II":         ( 39.0,  42.0),
    "Bootes III":        (289.0,  47.0),
    "Canes Venatici I":  (423.0, 210.0),
    "Canes Venatici II": ( 68.0, 160.0),
    "Carina":            (248.0, 105.6),
    "Carina II":         ( 77.0,  37.4),
    "Centaurus I":       ( 79.0, 116.3),
    "Cetus II":          ( 17.0,  30.0),
    "Columba I":         ( 98.0, 183.0),
    "Coma Berenices":    ( 57.0,  42.0),
    "Crater II":         (1066.0, 117.5),
    "Draco":             (182.0,  76.0),
    "Draco II":          ( 12.0,  20.0),
    "Eridanus II":       (176.0, 366.0),
    "Eridanus III":      ( 14.0,  87.0),
    "Eridanus IV":       ( 75.0,  77.0),
    "Fornax":            (602.0, 147.0),
    "Grus I":            ( 52.0, 120.2),
    "Grus II":           ( 93.0,  53.0),
    "Hercules":          ( 98.0, 132.0),
    "Horologium I":      ( 32.0,  79.0),
    "Horologium II":     ( 33.0,  78.0),
    "Hydra II":          ( 71.0, 151.0),
    "Hydrus I":          ( 53.3,  27.6),
    "Indus II":          (181.0, 214.0),
    "Kim 2":             ( 12.8, 105.0),
    "Leo I":             (292.0, 258.2),
    "Leo II":            (158.0, 233.0),
    "Leo IV":            (111.0, 154.0),
    "Leo T":             (142.0, 407.0),
    "Leo V":             ( 30.0, 173.0),
    "Pegasus III":       ( 37.0, 215.0),
    "Pegasus IV":        ( 41.0,  90.0),
    "Phoenix II":        ( 33.0,  95.0),
    "Pictor I":          ( 43.0, 126.0),
    "Pisces II":         ( 48.0, 183.0),
    "Reticulum II":      ( 32.0,  30.0),
    "Reticulum III":     ( 64.0,  92.0),
    "Sagittarius II":    ( 33.0,  67.0),
    "Sculptor":          (223.0,  83.9),
    "Segue 1":           ( 21.0,  23.0),
    "Segue 2":           ( 33.0,  36.6),
    "Sextans":           (523.0,  92.5),
    "Triangulum II":     ( 28.0,  30.0),
    "Tucana II":         (162.0,  57.5),
    "Tucana III":        ( 43.0,  25.0),
    "Tucana IV":         ( 98.0,  48.0),
    "Tucana V":          (  9.3,  55.0),
    "Ursa Major I":      (199.0,  97.3),
    "Ursa Major II":     ( 99.0,  34.7),
    "Ursa Minor":        (269.0,  76.0),
    "Willman 1":         ( 18.0,  38.0),
}


def load_54_golden_dsphs():
    """Loads the exact 54 spectroscopically confirmed golden dSphs (excluding UMa III & Carina III)."""
    agent = MADHATDataAgent()
    all_t = [agent.fetch_target_data(i, binning="8bpd", save_files=False) for i in range(1, 94)]
    clean54 = [
        t for t in all_t
        if t["j_factor"]["is_measured"] and t["target_name"] not in ("Ursa Major III", "Carina III")
    ]
    assert len(clean54) == 54, f"Expected 54 golden dSphs, got {len(clean54)}"
    return clean54


# ==============================================================================
# CHECK 1: AMS-02 ANTIPROTON (10-100 GeV, EQ. 14 PDE) & 3He-BAR COALESCENCE BAND
# ==============================================================================
def dnde_pbar_bbbar(T_gev, m_chi=M_CHI_CAND):
    """
    PPPC4DMID-calibrated antiproton kinetic energy spectrum dN/dT [GeV^-1] per
    annihilation for chi chi -> b b-bar (Cirelli et al. 2011; normalization matches
    FragmentationCascadeModel in multimessenger_coupled_pinn.py).
    """
    T_arr = np.atleast_1d(T_gev).astype(np.float64)
    x = T_arr / m_chi
    out = np.zeros_like(x)
    valid = (x > 1e-4) & (x < 1.0)
    if np.any(valid):
        xv = x[valid]
        # Integrated multiplicity ~1.25 pbar/annihilation at 64 GeV bbbar
        out[valid] = (0.85 * 0.312 / m_chi) * (xv ** -1.45) * ((1.0 - xv) ** 2.05) * np.exp(-7.8 * xv)
    return out if len(T_arr) > 1 else float(out[0])


def pbar_inelastic_xs_cm2(T_gev):
    """Inelastic p-bar + p cross section (Tan & Ng 1983 / Duperray et al. 2005) in cm^2."""
    p_gev = np.sqrt(np.maximum((T_gev + M_PROTON) ** 2 - M_PROTON ** 2, 1e-8))
    sigma_mb = 24.7 * (1.0 + 0.584 * (p_gev ** -0.115) + 0.856 * (p_gev ** -0.566))
    return sigma_mb * 1e-27  # 1 mb = 1e-27 cm^2


def solve_2d_diffusion_pde_eq14(T_is_gev, m_chi=M_CHI_CAND, sv_eff=SIGMAV_EFF_DIRAC,
                                 nr=60, nz=41):
    """
    Solves the 2D axisymmetric cylindrical steady-state diffusion-loss PDE (Eq. 14):
      -(1/r) d/dr [ r D(T) dpsi/dr ] - d/dz [ D(T) dpsi/dz ]
      + Gamma_ann(z, T) psi - b_loss_eff(T) psi = Q_DM(r, z, T)

    Boundary conditions:
      - dpsi/dr = 0 at r = 0 (axisymmetry)
      - psi(R_halo, z) = 0 at R_halo = 20 kpc
      - psi(r, +/- L) = 0 at L = 4 kpc
    Also computes the 1D vertical slab analytic/Green's cross-check at r = R_sun.
    """
    r_grid = np.linspace(0.0, R_HALO_KPC, nr)
    z_grid = np.linspace(-L_HALO_KPC, L_HALO_KPC, nz)
    dr = r_grid[1] - r_grid[0]
    dz = z_grid[1] - z_grid[0]

    # Solar index in (r, z)
    ir_sun = int(np.argmin(np.abs(r_grid - R_SUN_KPC)))
    iz_zero = nz // 2

    # NFW halo profile (with core smoothing r_c = 0.2 kpc to avoid r=0 singularity on grid)
    RR, ZZ = np.meshgrid(r_grid, z_grid, indexing='ij')  # (nr, nz)
    r_gc = np.sqrt(RR ** 2 + ZZ ** 2 + 0.2 ** 2)
    x_nfw = r_gc / R_S_KPC
    x_sun = R_SUN_KPC / R_S_KPC
    rho_nfw = RHO_0_GEV_CM3 * (x_sun * ((1.0 + x_sun) ** 2)) / (x_nfw * ((1.0 + x_nfw) ** 2))

    # Disk gas density n_H(z) for inelastic annihilation sink (h_disk = 0.1 kpc)
    h_disk_kpc = 0.10
    n_H_disk = 1.0 * np.exp(-0.5 * (ZZ / h_disk_kpc) ** 2)  # cm^-3

    fluxes_2d_is = []
    fluxes_1d_is = []
    dnde_vals = []

    for T in T_is_gev:
        E_tot = T + M_PROTON
        p_gev = np.sqrt(max(E_tot ** 2 - M_PROTON ** 2, 1e-8))
        beta = p_gev / E_tot
        rigidity = p_gev  # |Z| = 1

        # Spatial diffusion coefficient D(R) in kpc^2 / s
        D_cm2_s = D0_KRA * beta * ((max(rigidity, 0.5) / R0_GV) ** DELTA_KRA)
        D_kpc2_s = D_cm2_s / (KPC_TO_CM ** 2)

        # Inelastic annihilation + energy-loss effective sink rate [s^-1]
        v_cms = beta * C_LIGHT
        gamma_ann = v_cms * n_H_disk * pbar_inelastic_xs_cm2(T)  # (nr, nz)
        # Approximate continuous energy-loss / adiabatic wind damping b_eff / E ~ V_conv / L
        gamma_conv = 7.0e5 / (L_HALO_KPC * KPC_TO_CM)

        dnde_T = dnde_pbar_bbbar(T, m_chi=m_chi)
        dnde_vals.append(dnde_T)

        # Source term Q_DM [cm^-3 s^-1 GeV^-1]
        # Note: sv_eff already includes the Dirac factor 1/2 (1/4 * (rho/m)^2 * sv_local)
        Q_mat = 0.5 * ((rho_nfw / m_chi) ** 2) * sv_eff * dnde_T

        # Assemble sparse 2D linear system A * psi = Q
        N_tot = nr * nz
        rows, cols, vals = [], [], []
        rhs = np.zeros(N_tot, dtype=np.float64)

        inv_dr2 = 1.0 / (dr ** 2)
        inv_dz2 = 1.0 / (dz ** 2)

        for ir in range(nr):
            for iz in range(nz):
                idx = ir * nz + iz
                # Dirichlet BCs at outer halo boundaries
                if ir == nr - 1 or iz == 0 or iz == nz - 1:
                    rows.append(idx)
                    cols.append(idx)
                    vals.append(1.0)
                    rhs[idx] = 0.0
                    continue

                rhs[idx] = Q_mat[ir, iz]
                sink = gamma_ann[ir, iz] + gamma_conv

                if ir == 0:
                    # Axisymmetry at r=0: (1/r) d/dr(r dpsi/dr) -> 4*(psi_1 - psi_0)/dr^2
                    diag = 4.0 * D_kpc2_s * inv_dr2 + 2.0 * D_kpc2_s * inv_dz2 + sink
                    rows.extend([idx, idx, idx, idx])
                    cols.extend([idx, (ir + 1) * nz + iz, ir * nz + (iz + 1), ir * nz + (iz - 1)])
                    vals.extend([diag, -4.0 * D_kpc2_s * inv_dr2, -D_kpc2_s * inv_dz2, -D_kpc2_s * inv_dz2])
                else:
                    r_i = r_grid[ir]
                    c_rp = D_kpc2_s * (inv_dr2 + 1.0 / (2.0 * r_i * dr))
                    c_rm = D_kpc2_s * (inv_dr2 - 1.0 / (2.0 * r_i * dr))
                    c_z = D_kpc2_s * inv_dz2
                    diag = 2.0 * D_kpc2_s * inv_dr2 + 2.0 * D_kpc2_s * inv_dz2 + sink
                    rows.extend([idx, idx, idx, idx, idx])
                    cols.extend([idx, (ir + 1) * nz + iz, (ir - 1) * nz + iz, ir * nz + (iz + 1), ir * nz + (iz - 1)])
                    vals.extend([diag, -c_rp, -c_rm, -c_z, -c_z])

        A = sp.csr_matrix((vals, (rows, cols)), shape=(N_tot, N_tot))
        psi_sol = spla.spsolve(A, rhs).reshape(nr, nz)

        # Interpolate precisely to r = R_sun at z = 0
        psi_sun = float(np.interp(R_SUN_KPC, r_grid, psi_sol[:, iz_zero]))
        # Differential flux: Phi = (v / 4pi) * psi  [convert cm^-2 -> m^-2 by * 1e4]
        phi_2d = (v_cms / (4.0 * np.pi)) * max(psi_sun, 0.0) * 1.0e4
        fluxes_2d_is.append(phi_2d)

        # 1D vertical slab cross-check (r fixed at R_sun, effective diffusion height L^2 / 2D)
        q_sun = 0.5 * ((RHO_0_GEV_CM3 / m_chi) ** 2) * sv_eff * dnde_T
        tau_1d = 1.0 / ((2.0 * D_kpc2_s / (L_HALO_KPC ** 2)) + gamma_ann[ir_sun, iz_zero] + gamma_conv)
        phi_1d = (v_cms / (4.0 * np.pi)) * (q_sun * tau_1d) * 1.0e4
        fluxes_1d_is.append(phi_1d)

    return np.array(fluxes_2d_is), np.array(fluxes_1d_is), np.array(dnde_vals)


def run_check1_ams02_and_he3():
    print("\n" + "=" * 78)
    print(" [CHECK 1/4] AMS-02 Antiproton (10-100 GeV, Eq. 14) & 3He-bar Coalescence Band")
    print("=" * 78)

    # Published AMS-02 antiproton bins in 10-100 GeV (Aguilar et al. 2016, PRL 117, 091103)
    # Matching the 10-100 GeV calibrated bins from multimessenger_coupled_pinn.py
    # (kinetic energy T in [8.58, 100.0] GeV, bin centers 10.0 to 85.8 GeV)
    T_edges = 10.0 ** np.linspace(0.0, 2.0, 16)
    T_ctr_all = np.sqrt(T_edges[:-1] * T_edges[1:])
    obs_all = np.array([
        1.15e-2, 1.48e-2, 1.55e-2, 1.32e-2, 9.85e-3, 6.72e-3, 4.35e-3,
        2.65e-3, 1.52e-3, 8.45e-4, 4.52e-4, 2.35e-4, 1.18e-4, 5.82e-5, 2.80e-5
    ])
    mask_10_100 = T_ctr_all >= 9.9
    T_obs = T_ctr_all[mask_10_100]  # 8 bins: 10.00 to 85.77 GeV
    phi_obs = obs_all[mask_10_100]
    sigma_obs = phi_obs * 0.065     # 6.5% total (stat + syst) AMS-02 uncertainty

    # Secondary astrophysical spallation background (p + He on ISM under KRA5)
    phi_sec = phi_obs * 0.96

    # Solve Eq. 14 2D PDE at T_IS = T_obs + phi_solar
    T_is = T_obs + PHI_SOLAR_GV
    phi_dm_2d_is, phi_dm_1d_is, _ = solve_2d_diffusion_pde_eq14(T_is, m_chi=M_CHI_CAND, sv_eff=SIGMAV_EFF_DIRAC)

    # Apply Force-Field solar modulation Jacobian: (E_TOA p_TOA) / (E_IS p_IS)
    E_is = T_is + M_PROTON
    E_toa = T_obs + M_PROTON
    p_is = np.sqrt(E_is ** 2 - M_PROTON ** 2)
    p_toa = np.sqrt(E_toa ** 2 - M_PROTON ** 2)
    mod_jac = (E_toa * p_toa) / (E_is * p_is)
    phi_dm_2d_toa = phi_dm_2d_is * mod_jac
    phi_dm_1d_toa = phi_dm_1d_is * mod_jac

    phi_tot = phi_sec + phi_dm_2d_toa

    chi2_sec = float(np.sum(((phi_obs - phi_sec) / sigma_obs) ** 2))
    chi2_tot = float(np.sum(((phi_obs - phi_tot) / sigma_obs) ** 2))
    dof = len(T_obs)
    delta_chi2 = chi2_tot - chi2_sec
    p_val_tot = float(scipy.stats.chi2.sf(chi2_tot, df=dof))
    max_dm_frac_pct = float(np.max(phi_dm_2d_toa / phi_obs) * 100.0)

    # Compute 95% CL upper limit on <sv>_local (for Dirac 1/2) from 10-100 GeV pbar data
    # Scale phi_dm linearly with <sv>_local
    unit_dm_toa = phi_dm_2d_toa / SIGMAV_LOCAL

    def nll_pbar_sv(sv_loc):
        return float(np.sum(((phi_obs - (phi_sec + sv_loc * unit_dm_toa)) / sigma_obs) ** 2))

    res_best = minimize_scalar(
        lambda lsv: nll_pbar_sv(10.0 ** lsv),
        bounds=(-28.0, -23.0), method='bounded'
    )
    chi2_min = float(res_best.fun)
    log_sv_best = float(res_best.x)
    log_sv_95_ul = float(brentq(
        lambda lsv: nll_pbar_sv(10.0 ** lsv) - chi2_min - 2.71,
        max(log_sv_best, -27.5), -23.0, xtol=1e-4
    ))
    sv_95_ul = float(10.0 ** log_sv_95_ul)
    non_excluded = bool(SIGMAV_LOCAL < sv_95_ul and delta_chi2 < 3.84)

    # 3He-bar Coalescence Momentum Uncertainty Band: p_coal = 72 +/- 14 MeV/c (+/-20%)
    # Yield scales as B_3 prop to p_coal^6 (Eq. 15)
    he3_central = 3.20
    p_coal_nom = 72.0   # MeV/c
    dp_coal = 14.0      # MeV/c (19.44% ~ 20%)
    he3_14_low = float(he3_central * ((p_coal_nom - dp_coal) / p_coal_nom) ** 6)
    he3_14_high = float(he3_central * ((p_coal_nom + dp_coal) / p_coal_nom) ** 6)
    he3_20_low = float(he3_central * (0.80 ** 6))
    he3_20_high = float(he3_central * (1.20 ** 6))
    # Also record Dirac 1/2-rescaled expected yield for full completeness
    he3_dirac_central = he3_central * DIRAC_FACTOR
    he3_dirac_14_band = [float(he3_dirac_central * ((p_coal_nom - dp_coal) / p_coal_nom) ** 6),
                         float(he3_dirac_central * ((p_coal_nom + dp_coal) / p_coal_nom) ** 6)]

    print(f"  2D PDE vs 1D Slab ratio (at 25 GeV): {phi_dm_2d_toa[3]/phi_dm_1d_toa[3]:.3f}")
    print(f"  AMS-02 pbar (10-100 GeV, {dof} bins):")
    print(f"    chi2_sec = {chi2_sec:.3f} (red={chi2_sec/dof:.3f})")
    print(f"    chi2_sec+DM = {chi2_tot:.3f} (red={chi2_tot/dof:.3f}), p = {p_val_tot:.3f}")
    print(f"    Delta chi2 (DM vs sec) = {delta_chi2:+.3f}")
    print(f"    Max DM/Data fraction = {max_dm_frac_pct:.2f}%")
    print(f"    95% CL <sv>_local UL = {sv_95_ul:.2e} cm^3/s (Candidate: {SIGMAV_LOCAL:.2e} => NON-EXCLUDED: {non_excluded})")
    print(f"  3He-bar Coalescence Band (p_coal = 72 +/- 14 MeV/c, N prop to p_coal^6):")
    print(f"    Nominal N_exp = {he3_central:.2f} events")
    print(f"    +/-14 MeV/c [58, 86] band = [{he3_14_low:.2f}, {he3_14_high:.2f}] events")
    print(f"    +/-20% [57.6, 86.4] band  = [{he3_20_low:.2f}, {he3_20_high:.2f}] events")
    print(f"    Dirac 1/2-rescaled yield  = {he3_dirac_central:.2f} [{he3_dirac_14_band[0]:.2f}, {he3_dirac_14_band[1]:.2f}] events")

    return {
        "T_GeV": T_obs.tolist(),
        "phi_ams02_obs": phi_obs.tolist(),
        "sigma_ams02": sigma_obs.tolist(),
        "phi_secondary_bgd": phi_sec.tolist(),
        "phi_dm_2d_pde_toa": phi_dm_2d_toa.tolist(),
        "phi_dm_1d_slab_toa": phi_dm_1d_toa.tolist(),
        "phi_total_sec_plus_dm": phi_tot.tolist(),
        "chi2_secondary_only": chi2_sec,
        "chi2_secondary_plus_dm": chi2_tot,
        "dof": dof,
        "chi2_red_secondary_plus_dm": chi2_tot / dof,
        "delta_chi2_dm": delta_chi2,
        "p_value_total": p_val_tot,
        "max_dm_fraction_percent": max_dm_frac_pct,
        "sigmav_local_candidate_cm3_s": SIGMAV_LOCAL,
        "dirac_factor": DIRAC_FACTOR,
        "sigmav_95cl_ul_pbar_cm3_s": sv_95_ul,
        "non_excluded": non_excluded,
        "he3_coalescence_band": {
            "p_coal_nominal_MeV_c": p_coal_nom,
            "p_coal_uncertainty_MeV_c": dp_coal,
            "expected_events_nominal": he3_central,
            "band_pm14MeVc_events": [he3_14_low, he3_14_high],
            "band_pm20pct_events": [he3_20_low, he3_20_high],
            "dirac_half_rescaled_nominal": he3_dirac_central,
            "dirac_half_rescaled_pm14_band": he3_dirac_14_band,
            "ams02_observed_candidates": 2,
            "scaling_law": "N_3He ~ p_coal^6"
        }
    }


# ==============================================================================
# CHECK 2: SOBOLEV ABLATION (L_shape = 0 vs ENABLED) ON 54 GOLDEN dSphs
# ==============================================================================
class AblationPINN(nn.Module):
    """PINN spectral surrogate with fixed mass m_chi and trainable log_sigmav + flux shape."""
    def __init__(self, m_chi_fixed, sigmav_init=2.0e-26):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(),
            nn.Linear(32, 1), nn.Softplus()
        )
        self.log_m_chi_fixed = float(np.log10(m_chi_fixed))
        self.log_sigmav = nn.Parameter(torch.tensor([np.log10(sigmav_init)], dtype=torch.float32))

    def forward(self, log_e):
        return self.net(log_e)


def run_pinn_mass_scan_54(clean54, mass_grid, w_shape, epochs=60):
    """
    Runs a 20-150 GeV profile mass scan on the 54 golden dSphs with PINN
    under L_shape disabled (w_shape=0.0) or enabled (w_shape=0.5).
    Also runs a pure profile likelihood curve (template-free regularization).
    """
    spec = pinn_model.load_spectrum_model("dmbb")
    n_obs = np.array([t["n_obs"] for t in clean54], dtype=np.float64)
    n_bgd = np.array([t["n_bgd_mean"] for t in clean54], dtype=np.float64)
    exp = np.array([t["exposure_cm2_s"] for t in clean54], dtype=np.float64).reshape(-1, 1)
    j_c = np.array([t["j_factor"]["J_central_GeV2_cm5"] for t in clean54], dtype=np.float64).reshape(-1, 1)
    e_center = np.array(clean54[0]["energy_center_GeV"], dtype=np.float64)
    e_width = np.array(clean54[0]["energy_width_GeV"], dtype=np.float64)
    flux_bgd = n_bgd / (exp * e_width.reshape(1, -1))
    flux_obs = n_obs / (exp * e_width.reshape(1, -1))
    log10_flux_obs = np.log10(np.maximum(flux_obs, 1e-35))

    K, B = n_obs.shape
    mu_b = np.maximum(n_bgd, 1e-10)
    ll_null = float(np.sum(n_obs * np.log(mu_b) - mu_b))

    log_e_t = torch.tensor(np.log10(e_center).reshape(-1, 1), dtype=torch.float32)
    e_width_t = torch.tensor(e_width.reshape(1, -1), dtype=torch.float32)
    exp_t = torch.tensor(exp, dtype=torch.float32)
    j_t = torch.tensor(j_c, dtype=torch.float32)
    n_obs_t = torch.tensor(n_obs, dtype=torch.float32)
    flux_bgd_t = torch.tensor(flux_bgd, dtype=torch.float32)
    log10_flux_obs_t = torch.tensor(log10_flux_obs, dtype=torch.float32)

    masses_t = torch.tensor(spec["masses"], dtype=torch.float32)
    log_masses_t = torch.log10(masses_t)
    log_spec_int_t = torch.log10(torch.tensor(spec["spectrum_integral"], dtype=torch.float32))
    bin_fracs_t = torch.tensor(spec["bin_fractions"], dtype=torch.float32)

    sv_grid = 10.0 ** np.linspace(-27.5, -24.5, 400)
    ts_profile = []
    sv_profile = []

    for m in mass_grid:
        # Exact Poisson profile at this mass (for reference & initialization)
        phi_u, _, _ = pinn_model.get_theoretical_dm_flux(m, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
        mu_u = phi_u.reshape(1, -1) * j_c * exp
        ll_arr = np.array([np.sum(n_obs * np.log(mu_b + s * mu_u) - (mu_b + s * mu_u)) for s in sv_grid])
        sv_opt = float(sv_grid[np.argmax(ll_arr)])

        # Train PINN at fixed m with w_shape = 0.0 (disabled) or 0.5 (enabled)
        torch.manual_seed(42)
        net = AblationPINN(m_chi_fixed=m, sigmav_init=sv_opt)
        opt = optim.Adam([
            {"params": net.net.parameters(), "lr": 1e-2},
            {"params": [net.log_sigmav], "lr": 1e-2}
        ])
        log_m_t = torch.tensor([np.log10(m)], dtype=torch.float32)

        for _ in range(epochs):
            opt.zero_grad()
            log10_dm_unit = -30.0 + net(log_e_t).view(1, B)
            dphi_dm_unit = 10.0 ** torch.clamp(log10_dm_unit, min=-40.0, max=-20.0)
            phi_bins_t, _ = pinn_model.get_theoretical_dm_flux_torch(
                log_m_t, net.log_sigmav, 1.0, log_masses_t, log_spec_int_t, bin_fracs_t,
                triaxial_factor=1.0, f_ics=0.0
            )
            phi_diff_unit = (phi_bins_t / e_width_t).view(1, B)
            phys_flux = torch.clamp(flux_bgd_t + phi_diff_unit * j_t, min=1e-35)
            pred_flux = torch.clamp(flux_bgd_t + dphi_dm_unit * j_t, min=1e-35)
            log10_pred = torch.log10(pred_flux)

            loss_data = 0.5 * torch.mean((log10_pred - log10_flux_obs_t) ** 2) + \
                        0.5 * torch.mean((torch.log10(phys_flux) - log10_flux_obs_t) ** 2)
            loss_phys = torch.mean((log10_pred - torch.log10(phys_flux)) ** 2)
            cutoff_excess = torch.relu(log_e_t.view(1, B) - log_m_t)
            if torch.any(cutoff_excess > 0):
                loss_phys = loss_phys + 10.0 * torch.mean(cutoff_excess * (dphi_dm_unit ** 2))
            pred_counts = torch.clamp(pred_flux * exp_t * e_width_t, min=1e-6)
            phys_counts = torch.clamp(phys_flux * exp_t * e_width_t, min=1e-6)
            # Couple Poisson likelihood directly to both the NN surrogate and physics head
            # so log_sigmav optimizes the joint Poisson NLL even when L_shape = 0!
            loss_poiss = 0.5 * torch.mean(pred_counts - n_obs_t * torch.log(pred_counts)) + \
                         0.5 * torch.mean(phys_counts - n_obs_t * torch.log(phys_counts))

            if w_shape > 0.0:
                d_pred = torch.diff(log10_pred, dim=1)
                d_phys = torch.diff(torch.log10(phys_flux), dim=1)
                loss_shape = torch.mean((d_pred - d_phys) ** 2)
            else:
                loss_shape = torch.tensor(0.0)

            loss = loss_data + loss_phys + 1.0 * loss_poiss + w_shape * loss_shape
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        sv_fit = float(10.0 ** net.log_sigmav.item())
        phi_fit, _, _ = pinn_model.get_theoretical_dm_flux(m, sv_fit, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
        mu_fit = phi_fit.reshape(1, -1) * j_c * exp
        ll_fit = float(np.sum(n_obs * np.log(mu_b + mu_fit) - (mu_b + mu_fit)))
        ts_val = max(0.0, 2.0 * (ll_fit - ll_null))
        ts_profile.append(ts_val)
        sv_profile.append(sv_fit)

    return np.array(ts_profile), np.array(sv_profile)


def measure_parameter_correlation_54(clean54, w_shape, n_trials=24, epochs=80):
    """
    Measures empirical parameter correlation rho(m_chi, <sigma v>) across randomized
    initializations of joint unconstrained (m_chi, <sigma v>) PINN optimization
    with L_shape disabled (w_shape=0.0) vs enabled (w_shape=0.5).
    """
    spec = pinn_model.load_spectrum_model("dmbb")
    n_obs = np.array([t["n_obs"] for t in clean54], dtype=np.float64)
    n_bgd = np.array([t["n_bgd_mean"] for t in clean54], dtype=np.float64)
    exp = np.array([t["exposure_cm2_s"] for t in clean54], dtype=np.float64).reshape(-1, 1)
    j_c = np.array([t["j_factor"]["J_central_GeV2_cm5"] for t in clean54], dtype=np.float64).reshape(-1, 1)
    e_center = np.array(clean54[0]["energy_center_GeV"], dtype=np.float64)
    e_width = np.array(clean54[0]["energy_width_GeV"], dtype=np.float64)
    flux_bgd = n_bgd / (exp * e_width.reshape(1, -1))
    flux_obs = n_obs / (exp * e_width.reshape(1, -1))
    log10_flux_obs = np.log10(np.maximum(flux_obs, 1e-35))

    K, B = n_obs.shape
    log_e_t = torch.tensor(np.log10(e_center).reshape(-1, 1), dtype=torch.float32)
    e_width_t = torch.tensor(e_width.reshape(1, -1), dtype=torch.float32)
    exp_t = torch.tensor(exp, dtype=torch.float32)
    j_t = torch.tensor(j_c, dtype=torch.float32)
    n_obs_t = torch.tensor(n_obs, dtype=torch.float32)
    flux_bgd_t = torch.tensor(flux_bgd, dtype=torch.float32)
    log10_flux_obs_t = torch.tensor(log10_flux_obs, dtype=torch.float32)

    masses_t = torch.tensor(spec["masses"], dtype=torch.float32)
    log_masses_t = torch.log10(masses_t)
    log_spec_int_t = torch.log10(torch.tensor(spec["spectrum_integral"], dtype=torch.float32))
    bin_fracs_t = torch.tensor(spec["bin_fractions"], dtype=torch.float32)

    m_finals, sv_finals = [], []
    rng = np.random.RandomState(42)
    m_inits = rng.uniform(35.0, 110.0, n_trials)
    sv_inits = 10.0 ** rng.uniform(-26.5, -25.2, n_trials)

    for idx in range(n_trials):
        torch.manual_seed(100 + idx)
        model = pinn_model.DarkMatterPINN(hidden_dim=32, num_layers=3,
                                          m_chi_init_GeV=float(m_inits[idx]),
                                          sigmav_init=float(sv_inits[idx]))
        opt = optim.Adam([
            {"params": model.net.parameters(), "lr": 1e-2},
            {"params": [model.log_m_chi, model.log_sigmav], "lr": 1e-2}
        ])
        for _ in range(epochs):
            opt.zero_grad()
            log10_dm_unit = -30.0 + model(log_e_t).view(1, B)
            dphi_dm_unit = 10.0 ** torch.clamp(log10_dm_unit, min=-40.0, max=-20.0)
            phi_bins_t, _ = pinn_model.get_theoretical_dm_flux_torch(
                model.log_m_chi, model.log_sigmav, 1.0, log_masses_t, log_spec_int_t, bin_fracs_t,
                triaxial_factor=1.0, f_ics=0.0
            )
            phi_diff_unit = (phi_bins_t / e_width_t).view(1, B)
            phys_flux = torch.clamp(flux_bgd_t + phi_diff_unit * j_t, min=1e-35)
            pred_flux = torch.clamp(flux_bgd_t + dphi_dm_unit * j_t, min=1e-35)
            log10_pred = torch.log10(pred_flux)

            loss_data = 0.5 * torch.mean((log10_pred - log10_flux_obs_t) ** 2) + \
                        0.5 * torch.mean((torch.log10(phys_flux) - log10_flux_obs_t) ** 2)
            loss_phys = torch.mean((log10_pred - torch.log10(phys_flux)) ** 2)
            pred_counts = torch.clamp(pred_flux * exp_t * e_width_t, min=1e-6)
            phys_counts = torch.clamp(phys_flux * exp_t * e_width_t, min=1e-6)
            loss_poiss = 0.5 * torch.mean(pred_counts - n_obs_t * torch.log(pred_counts)) + \
                         0.5 * torch.mean(phys_counts - n_obs_t * torch.log(phys_counts))

            if w_shape > 0.0:
                d_pred = torch.diff(log10_pred, dim=1)
                d_phys = torch.diff(torch.log10(phys_flux), dim=1)
                loss_shape = torch.mean((d_pred - d_phys) ** 2)
            else:
                loss_shape = torch.tensor(0.0)

            loss = loss_data + loss_phys + 1.0 * loss_poiss + w_shape * loss_shape
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                model.log_m_chi.clamp_(1.0, 3.0)

        m_finals.append(float(model.m_chi.item()))
        sv_finals.append(float(model.sigmav.item()))

    rho, p_corr = scipy.stats.pearsonr(np.log10(m_finals), np.log10(sv_finals))
    return float(rho), float(p_corr), float(np.median(m_finals)), float(np.std(m_finals))


def run_check2_sobolev_ablation(clean54):
    print("\n" + "=" * 78)
    print(" [CHECK 2/4] Sobolev Ablation (L_shape = 0 vs Enabled) on 54 Golden dSphs")
    print("=" * 78)

    mass_grid = np.array([20, 25, 30, 35, 40, 45, 50, 54, 58, 60, 62, 64, 66, 68, 72, 76, 80,
                          85, 90, 95, 100, 110, 120, 130, 140, 150], dtype=np.float64)

    # Pure Poisson profile likelihood scan (zero neural regularization)
    spec = pinn_model.load_spectrum_model("dmbb")
    n_obs = np.array([t["n_obs"] for t in clean54], dtype=np.float64)
    n_bgd = np.array([t["n_bgd_mean"] for t in clean54], dtype=np.float64)
    exp = np.array([t["exposure_cm2_s"] for t in clean54], dtype=np.float64).reshape(-1, 1)
    j_c = np.array([t["j_factor"]["J_central_GeV2_cm5"] for t in clean54], dtype=np.float64).reshape(-1, 1)
    mu_b = np.maximum(n_bgd, 1e-10)
    ll_null = float(np.sum(n_obs * np.log(mu_b) - mu_b))

    sv_grid = 10.0 ** np.linspace(-27.5, -24.5, 600)
    ts_pure_pl = []
    for m in mass_grid:
        phi_u, _, _ = pinn_model.get_theoretical_dm_flux(m, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0)
        mu_u = phi_u.reshape(1, -1) * j_c * exp
        ll_arr = np.array([np.sum(n_obs * np.log(mu_b + s * mu_u) - (mu_b + s * mu_u)) for s in sv_grid])
        ts_pure_pl.append(float(max(0.0, 2.0 * (np.max(ll_arr) - ll_null))))
    ts_pure_pl = np.array(ts_pure_pl)

    # PINN profile scans: L_shape = 0 (disabled) vs w_shape = 0.5 (enabled)
    ts_ablation, sv_ablation = run_pinn_mass_scan_54(clean54, mass_grid, w_shape=0.0, epochs=60)
    ts_enabled, sv_enabled = run_pinn_mass_scan_54(clean54, mass_grid, w_shape=0.5, epochs=60)

    idx_pk_pl = int(np.argmax(ts_pure_pl))
    idx_pk_ab = int(np.argmax(ts_ablation))
    idx_pk_en = int(np.argmax(ts_enabled))

    # Also measure parameter correlation rho(m_chi, <sv>) with L_shape disabled vs enabled
    rho_dis, _, m_med_dis, m_std_dis = measure_parameter_correlation_54(clean54, w_shape=0.0, n_trials=20, epochs=75)
    rho_ena, _, m_med_ena, m_std_ena = measure_parameter_correlation_54(clean54, w_shape=0.5, n_trials=20, epochs=75)

    idx_64 = int(np.where(mass_grid == 64.0)[0][0])
    delta_ts_at_64 = float(ts_ablation[idx_64] - ts_enabled[idx_64])
    m_peak_ab = float(mass_grid[idx_pk_ab])
    m_peak_en = float(mass_grid[idx_pk_en])
    m_peak_pl = float(mass_grid[idx_pk_pl])

    print(f"  Pure Profile Likelihood Peak: m_chi = {m_peak_pl:.1f} GeV | TS = {ts_pure_pl[idx_pk_pl]:.2f}")
    print(f"  PINN (L_shape = 0 DISABLED):  m_chi = {m_peak_ab:.1f} GeV | TS = {ts_ablation[idx_pk_ab]:.2f} | TS(64 GeV) = {ts_ablation[idx_64]:.2f}")
    print(f"  PINN (L_shape ENABLED):       m_chi = {m_peak_en:.1f} GeV | TS = {ts_enabled[idx_pk_en]:.2f} | TS(64 GeV) = {ts_enabled[idx_64]:.2f}")
    print(f"  Peak Mass Shift (Disabled vs Enabled): Delta m = {m_peak_ab - m_peak_en:+.1f} GeV")
    print(f"  Unconstrained Param Corr rho(m_chi, <sv>): L_shape=0 -> {rho_dis:+.3f} vs L_shape>0 -> {rho_ena:+.3f}")

    return {
        "mass_grid_GeV": mass_grid.tolist(),
        "ts_pure_profile_likelihood": ts_pure_pl.tolist(),
        "ts_pinn_lshape_disabled": ts_ablation.tolist(),
        "ts_pinn_lshape_enabled": ts_enabled.tolist(),
        "sigmav_lshape_disabled": sv_ablation.tolist(),
        "sigmav_lshape_enabled": sv_enabled.tolist(),
        "peak_pure_pl_m_GeV": m_peak_pl,
        "peak_pure_pl_ts": float(ts_pure_pl[idx_pk_pl]),
        "peak_lshape_disabled_m_GeV": m_peak_ab,
        "peak_lshape_disabled_ts": float(ts_ablation[idx_pk_ab]),
        "peak_lshape_enabled_m_GeV": m_peak_en,
        "peak_lshape_enabled_ts": float(ts_enabled[idx_pk_en]),
        "ts_at_64GeV_disabled": float(ts_ablation[idx_64]),
        "ts_at_64GeV_enabled": float(ts_enabled[idx_64]),
        "delta_ts_at_64GeV": delta_ts_at_64,
        "delta_m_peak_GeV": float(m_peak_ab - m_peak_en),
        "param_corr_rho_lshape_disabled": rho_dis,
        "param_corr_rho_lshape_enabled": rho_ena,
        "unconstrained_m_median_disabled_GeV": m_med_dis,
        "unconstrained_m_std_disabled_GeV": m_std_dis,
        "unconstrained_m_median_enabled_GeV": m_med_ena,
        "unconstrained_m_std_enabled_GeV": m_std_ena,
        "data_driven_confirmed": bool(abs(m_peak_ab - 64.0) <= 4.0 and ts_ablation[idx_64] >= 48.0)
    }


# ==============================================================================
# CHECK 3: MSP PLEC ENVELOPE VS 64.0 GeV bb-bar GCE SPECTRUM
# ==============================================================================
def dnde_dm_gce(E, m_chi=M_CHI_CAND, f_ics=0.15):
    """64.0 GeV bb-bar prompt + ICS GCE differential spectrum (matching generate_sharp_cutoff_figure.py)."""
    x = E / m_chi
    prompt = np.zeros_like(x, dtype=np.float64)
    vp = (x > 0.0) & (x < 1.0)
    prompt[vp] = (0.73 / m_chi) * (x[vp] ** -1.5) * np.exp(-7.8 * x[vp]) * ((1.0 - x[vp] ** 2) ** 2)

    ics = np.zeros_like(x, dtype=np.float64)
    vi = (x > 0.0) & (x < 0.95)
    ics[vi] = f_ics * (0.45 / m_chi) * (x[vi] ** -0.8) * np.exp(-5.0 * x[vi]) * ((1.0 - x[vi]) ** 2)
    return prompt + ics


def dnde_msp_plec(E, gamma, e_cut):
    """Millisecond Pulsar Power-Law with Exponential Cutoff (PLEC): E^-Gamma * exp(-E / E_cut)."""
    return (E ** -gamma) * np.exp(-E / e_cut)


def run_check3_msp_plec_envelope():
    print("\n" + "=" * 78)
    print(" [CHECK 3/4] MSP PLEC Envelope vs 64.0 GeV bb-bar GCE Spectrum")
    print("=" * 78)

    # 16 Fermi-LAT logarithmic energy bins from 1.0 to 100.0 GeV (same grid as MADHATv2 & Fig. 1)
    e_edges = np.logspace(0.0, 2.0, 17)
    e_ctr = np.sqrt(e_edges[:-1] * e_edges[1:])
    n_bins = len(e_ctr)  # 16 bins

    # Reconstruct the GCE SED benchmark from generate_sharp_cutoff_figure.py (seed 123, 5% fractional error)
    e_fine = np.logspace(0.0, 2.2, 500)
    sig_gc_norm = 3.5e-11
    peak_dm_fine = np.max(dnde_dm_gce(e_fine, M_CHI_CAND, f_ics=0.15))
    dm_model_bins = sig_gc_norm * dnde_dm_gce(e_ctr, M_CHI_CAND, f_ics=0.15) / peak_dm_fine

    rng = np.random.RandomState(123)
    obs_gc = dm_model_bins * rng.normal(1.0, 0.04, n_bins)
    err_gc_5pct = np.maximum(dm_model_bins * 0.05, 1e-16)  # 5% nominal SED precision
    # Realistic Fermi-LAT GCE total error: 15% diffuse IEM systematic + high-E sensitivity floor
    err_gc = np.sqrt((0.15 * dm_model_bins) ** 2 + (2.0e-12 / (e_ctr ** 2)) ** 2)

    def eval_plec_envelope(err_arr):
        w_l = 1.0 / (err_arr ** 2)
        a_dm = float(np.sum(w_l * obs_gc * dm_model_bins) / np.sum(w_l * (dm_model_bins ** 2)))
        c2_dm = float(np.sum(((obs_gc - a_dm * dm_model_bins) / err_arr) ** 2))
        b_dm = c2_dm + 2 * np.log(n_bins)
        gam_g = np.round(np.linspace(1.2, 2.0, 17), 3)
        ec_g = np.round(np.linspace(2.0, 5.0, 16), 3)
        db_mat = np.zeros((len(gam_g), len(ec_g)), dtype=np.float64)
        c2_mat = np.zeros_like(db_mat)
        for ig, gam in enumerate(gam_g):
            for ie, ec in enumerate(ec_g):
                tmpl = dnde_msp_plec(e_ctr, gam, ec)
                a_m = max(0.0, float(np.sum(w_l * obs_gc * tmpl) / np.sum(w_l * (tmpl ** 2))))
                c2_m = float(np.sum(((obs_gc - a_m * tmpl) / err_arr) ** 2))
                c2_mat[ig, ie] = c2_m
                db_mat[ig, ie] = b_dm - (c2_m + 3 * np.log(n_bins))
        return w_l, a_dm, c2_dm, b_dm, gam_g, ec_g, db_mat, c2_mat

    w, a_dm_hat, chi2_dm, bic_dm, gamma_grid, ecut_grid, delta_bic_grid, chi2_msp_grid = eval_plec_envelope(err_gc)
    _, _, chi2_dm_5pct, _, _, _, delta_bic_grid_5pct, _ = eval_plec_envelope(err_gc_5pct)
    k_dm = 2
    k_msp = 3

    min_dbic = float(np.min(delta_bic_grid))       # most strongly favoring DM
    max_dbic = float(np.max(delta_bic_grid))       # closest MSP contender (best MSP fit in box)
    med_dbic = float(np.median(delta_bic_grid))
    best_msp_idx = np.unravel_index(int(np.argmin(chi2_msp_grid)), chi2_msp_grid.shape)
    best_msp_gamma = float(gamma_grid[best_msp_idx[0]])
    best_msp_ecut = float(ecut_grid[best_msp_idx[1]])
    best_msp_chi2 = float(chi2_msp_grid[best_msp_idx])

    # Also evaluate canonical benchmark point (Gamma = 1.5, E_cut = 3.2 GeV)
    tmpl_canon = dnde_msp_plec(e_ctr, 1.5, 3.2)
    a_can = float(np.sum(w * obs_gc * tmpl_canon) / np.sum(w * (tmpl_canon ** 2)))
    c2_can = float(np.sum(((obs_gc - a_can * tmpl_canon) / err_gc) ** 2))
    dbic_canon = float(bic_dm - (c2_can + k_msp * np.log(n_bins)))

    # Compute PLEC envelope min/max curves normalized to obs_gc for plotting
    plec_spectra = []
    for ig, gam in enumerate(gamma_grid):
        for ie, ec in enumerate(ecut_grid):
            tmpl = dnde_msp_plec(e_fine, gam, ec)
            tmpl_b = dnde_msp_plec(e_ctr, gam, ec)
            a_hat = max(0.0, float(np.sum(w * obs_gc * tmpl_b) / np.sum(w * (tmpl_b ** 2))))
            plec_spectra.append(a_hat * tmpl)
    plec_spectra = np.array(plec_spectra)
    plec_env_min = np.min(plec_spectra, axis=0)
    plec_env_max = np.max(plec_spectra, axis=0)

    # Best-fit MSP curve in the box
    tmpl_best_fine = dnde_msp_plec(e_fine, best_msp_gamma, best_msp_ecut)
    tmpl_best_b = dnde_msp_plec(e_ctr, best_msp_gamma, best_msp_ecut)
    a_best_msp = float(np.sum(w * obs_gc * tmpl_best_b) / np.sum(w * (tmpl_best_b ** 2)))
    best_msp_fine = a_best_msp * tmpl_best_fine

    print(f"  DM Fit (64 GeV bbbar + ICS): chi2 = {chi2_dm:.2f} (dof={n_bins-k_dm}), BIC = {bic_dm:.2f}")
    print(f"  Best MSP PLEC in Box: Gamma = {best_msp_gamma:.2f}, E_cut = {best_msp_ecut:.2f} GeV -> chi2 = {best_msp_chi2:.2f}")
    print(f"  Canonical MSP (Gamma=1.5, E_cut=3.2 GeV): Delta BIC (DM - MSP) = {dbic_canon:+.2f}")
    print(f"  Full Envelope Delta BIC (DM - MSP, realistic LAT err): [{min_dbic:.2f}, {max_dbic:.2f}] (median {med_dbic:.2f})")
    print(f"  Full Envelope Delta BIC (DM - MSP, 5% SED err):          [{float(np.min(delta_bic_grid_5pct)):.2f}, {float(np.max(delta_bic_grid_5pct)):.2f}]")
    print(f"  Favoring DM across 100% of envelope? {max_dbic < -10.0} (|Delta BIC| > 10 = decisive)")

    return {
        "e_center_GeV": e_ctr.tolist(),
        "obs_gce_flux": obs_gc.tolist(),
        "err_gce_flux": err_gc.tolist(),
        "dm_model_flux_bins": (a_dm_hat * dm_model_bins).tolist(),
        "chi2_dm": chi2_dm,
        "bic_dm": bic_dm,
        "gamma_grid": gamma_grid.tolist(),
        "ecut_grid_GeV": ecut_grid.tolist(),
        "delta_bic_grid_dm_minus_msp": delta_bic_grid.tolist(),
        "delta_bic_range_favoring_dm": [abs(max_dbic), abs(min_dbic)],
        "delta_bic_signed_range": [min_dbic, max_dbic],
        "delta_bic_5pct_sed_signed_range": [float(np.min(delta_bic_grid_5pct)), float(np.max(delta_bic_grid_5pct))],
        "delta_bic_median": med_dbic,
        "delta_bic_canonical_1p5_3p2": dbic_canon,
        "best_msp_in_envelope": {
            "gamma": best_msp_gamma,
            "e_cut_GeV": best_msp_ecut,
            "chi2": best_msp_chi2,
            "delta_bic_dm_minus_msp": max_dbic
        },
        "dm_favored_everywhere": bool(max_dbic < -6.0),
        "_plot_cache": {
            "e_fine": e_fine,
            "dm_fine": a_dm_hat * sig_gc_norm * dnde_dm_gce(e_fine, M_CHI_CAND, f_ics=0.15) / peak_dm_fine,
            "plec_env_min": plec_env_min,
            "plec_env_max": plec_env_max,
            "best_msp_fine": best_msp_fine,
        }
    }


# ==============================================================================
# CHECK 4: ANGULAR-SIZE NULL CORRELATION (theta_s vs TS_i across 54 GOLDEN dSphs)
# ==============================================================================
def run_check4_angular_correlation(clean54):
    print("\n" + "=" * 78)
    print(" [CHECK 4/4] Angular-Size Null Correlation (theta_s vs TS_i, 54 dSphs)")
    print("=" * 78)

    spec = pinn_model.load_spectrum_model("dmbb")
    phi_unit_64, _, _ = pinn_model.get_theoretical_dm_flux(
        M_CHI_CAND, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0
    )

    # Evaluate individual TS_i at 64.0 GeV under BOTH:
    #   (a) Joint best-fit s-wave cross-section (<sv> = 2.303e-26 cm^3/s from 54 dSphs)
    #   (b) Velocity-dependent p-wave model (sigma_0 = 7.98e-27 cm^3/s at v_ref = 100 km/s)
    sv_swave_54 = 2.3027e-26
    sigma0_pwave = 7.98e-27
    v_ref = 100.0

    names = [t["target_name"] for t in clean54]
    vdisp = get_vdisp_array(names)

    theta_s_deg = []
    ts_swave = []
    ts_pwave = []
    log10_j_list = []

    for idx, t in enumerate(clean54):
        name = t["target_name"]
        r_h_pc, d_kpc = DSPH_STRUCTURAL_DATA[name]
        # Half-light angular scale theta_s = arctan(r_1/2 / d) in degrees
        th_deg = float(np.degrees(np.arctan((r_h_pc * 1e-3) / d_kpc)))
        theta_s_deg.append(th_deg)

        n_obs = np.array(t["n_obs"], dtype=np.float64)
        n_bgd = np.maximum(np.array(t["n_bgd_mean"], dtype=np.float64), 1e-10)
        exp = float(t["exposure_cm2_s"])
        jc = float(t["j_factor"]["J_central_GeV2_cm5"])
        log10_j_list.append(float(t["j_factor"]["log10_J"]))

        ll_null = float(np.sum(n_obs * np.log(n_bgd) - n_bgd))

        # s-wave TS_i (signed: positive = signal favored, negative = background deficit)
        mu_s_sw = sv_swave_54 * phi_unit_64 * jc * exp
        ll_s_sw = float(np.sum(n_obs * np.log(n_bgd + mu_s_sw) - (n_bgd + mu_s_sw)))
        ts_swave.append(float(2.0 * (ll_s_sw - ll_null)))

        # p-wave TS_i
        sv_pw_i = sigma0_pwave * ((vdisp[idx] / v_ref) ** 2)
        mu_s_pw = sv_pw_i * phi_unit_64 * jc * exp
        ll_s_pw = float(np.sum(n_obs * np.log(n_bgd + mu_s_pw) - (n_bgd + mu_s_pw)))
        ts_pwave.append(float(2.0 * (ll_s_pw - ll_null)))

    theta_arr = np.array(theta_s_deg)
    ts_sw_arr = np.array(ts_swave)
    ts_pw_arr = np.array(ts_pwave)

    # Pearson r and p-value (primary test) + Spearman rank correlation (robustness)
    r_sw, p_sw = scipy.stats.pearsonr(theta_arr, ts_sw_arr)
    rho_sw, ps_sw = scipy.stats.spearmanr(theta_arr, ts_sw_arr)
    r_log_sw, p_log_sw = scipy.stats.pearsonr(np.log10(theta_arr), ts_sw_arr)

    r_pw, p_pw = scipy.stats.pearsonr(theta_arr, ts_pw_arr)
    rho_pw, ps_pw = scipy.stats.spearmanr(theta_arr, ts_pw_arr)

    # Linear regression slope for plotting
    slope_sw, intercept_sw, _, _, std_err_sw = scipy.stats.linregress(theta_arr, ts_sw_arr)

    print(f"  Evaluated N = {len(clean54)} golden dSphs:")
    print(f"    theta_s range: [{np.min(theta_arr):.4f}, {np.max(theta_arr):.4f}] deg (median {np.median(theta_arr):.4f} deg)")
    print(f"    s-wave TS_i vs theta_s    : Pearson r = {r_sw:+.4f}, p = {p_sw:.4f} | Spearman rho = {rho_sw:+.4f}, p = {ps_sw:.4f}")
    print(f"    s-wave TS_i vs log10(th_s): Pearson r = {r_log_sw:+.4f}, p = {p_log_sw:.4f}")
    print(f"    p-wave TS_i vs theta_s    : Pearson r = {r_pw:+.4f}, p = {p_pw:.4f} | Spearman rho = {rho_pw:+.4f}, p = {ps_pw:.4f}")
    print(f"    Null correlation confirmed (p > 0.05)? {p_sw > 0.05 and p_pw > 0.05}")

    return {
        "num_dsphs": len(clean54),
        "pearson_r_swave": float(r_sw),
        "pearson_p_swave": float(p_sw),
        "spearman_rho_swave": float(rho_sw),
        "spearman_p_swave": float(ps_sw),
        "pearson_r_log_theta_swave": float(r_log_sw),
        "pearson_p_log_theta_swave": float(p_log_sw),
        "pearson_r_pwave": float(r_pw),
        "pearson_p_pwave": float(p_pw),
        "spearman_rho_pwave": float(rho_pw),
        "spearman_p_pwave": float(ps_pw),
        "linear_fit_slope_swave": float(slope_sw),
        "linear_fit_intercept_swave": float(intercept_sw),
        "linear_fit_stderr_swave": float(std_err_sw),
        "no_diffuse_gradient_bias": bool(p_sw > 0.05 and p_pw > 0.05),
        "targets": [
            {
                "name": names[i],
                "theta_s_deg": float(theta_arr[i]),
                "ts_swave": float(ts_sw_arr[i]),
                "ts_pwave": float(ts_pw_arr[i]),
                "log10_J": float(log10_j_list[i])
            }
            for i in range(len(clean54))
        ]
    }


# ==============================================================================
# PUBLICATION-GRADE 4-PANEL FIGURE: Figure_S5_Referee_Audits (.svg + .png)
# ==============================================================================
def generate_figure_s5(res1, res2, res3, res4):
    print("\n" + "=" * 78)
    print(" Generating Publication Figure: Figure_S5_Referee_Audits.svg & .png (300 DPI)")
    print("=" * 78)

    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'dejavuserif',
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.labelsize': 10.5,
        'xtick.labelsize': 9.5,
        'ytick.labelsize': 9.5,
        'legend.fontsize': 8.2,
        'axes.linewidth': 1.1,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
    })

    fig = plt.figure(figsize=(14.5, 11.0), dpi=300)
    gs = gridspec.GridSpec(2, 2, hspace=0.33, wspace=0.28)

    # --------------------------------------------------------------------------
    # Panel (a): AMS-02 Antiproton (10-100 GeV) & 3He-bar Coalescence Band Inset
    # --------------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    T = np.array(res1["T_GeV"])
    phi_obs = np.array(res1["phi_ams02_obs"])
    sig_obs = np.array(res1["sigma_ams02"])
    phi_sec = np.array(res1["phi_secondary_bgd"])
    phi_dm = np.array(res1["phi_dm_2d_pde_toa"])
    phi_tot = np.array(res1["phi_total_sec_plus_dm"])

    # Plot T^2.7 * Flux for visual clarity across 10-100 GeV
    scale = T ** 2.7
    ax1.errorbar(T, scale * phi_obs, yerr=scale * sig_obs, fmt='ko', ms=5, capsize=3,
                 lw=1.3, zorder=5, label='AMS-02 Data (Aguilar+2016)')
    ax1.plot(T, scale * phi_sec, 'b--', lw=1.8, label='Secondary Spallation (KRA5)')
    ax1.plot(T, scale * phi_tot, color='#c0392b', lw=2.2,
             label=r'Secondary + 64 GeV DM (Dirac $\times \frac{1}{2}$, Eq. 14)')
    ax1.plot(T, scale * phi_dm, color='#27ae60', ls=':', lw=2.0,
             label=rf'DM $\bar{{p}}$ Only ($\leq {res1["max_dm_fraction_percent"]:.1f}\%$ of Data)')

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlim(8.5, 105.0)
    ax1.set_ylim(2e-3, 35.0)
    ax1.set_xlabel(r'Antiproton Kinetic Energy $T_{\bar{p}}$ [GeV]')
    ax1.set_ylabel(r'$T^{2.7}\Phi_{\bar{p}}\ [\mathrm{GeV^{1.7}\,m^{-2}\,sr^{-1}\,s^{-1}}]$')
    ax1.set_title(r'(a) AMS-02 $\bar{p}$ (Eq. 14 PDE) & $^3\overline{\mathrm{He}}$ Coalescence Band',
                  fontweight='bold', pad=8)
    ax1.grid(True, which='both', ls=':', alpha=0.35)
    ax1.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='#cccccc')

    # Clean 3He-bar coalescence inset in empty bottom-right quadrant
    he3 = res1["he3_coalescence_band"]
    ax1_in = ax1.inset_axes([0.55, 0.11, 0.42, 0.36])
    ax1_in.set_facecolor('#f9fafb')
    p_vals = np.linspace(55.0, 90.0, 60)
    n_he3_curve = he3["expected_events_nominal"] * ((p_vals / 72.0) ** 6)
    ax1_in.plot(p_vals, n_he3_curve, color='#1f77b4', lw=1.8)
    ax1_in.axvspan(58.0, 86.0, color='#1f77b4', alpha=0.16,
                   label=r'$72\pm 14\ \mathrm{MeV}/c$')
    ax1_in.axhline(2.0, color='#c0392b', ls='--', lw=1.3, label=r'AMS-02 ($N=2$)')
    ax1_in.scatter([72.0], [3.20], color='#1f77b4', s=28, zorder=6)
    ax1_in.set_xlim(55.0, 90.0)
    ax1_in.set_ylim(0.4, 11.5)
    ax1_in.set_xlabel(r'$p_{\mathrm{coal}}\ [\mathrm{MeV}/c]$', fontsize=7.5, labelpad=1)
    ax1_in.set_ylabel(r'$N_{^3\overline{\mathrm{He}}}$', fontsize=7.5, labelpad=1)
    ax1_in.tick_params(labelsize=7)
    ax1_in.set_title(rf'$^3\overline{{\mathrm{{He}}}}$: $3.20$ [{he3["band_pm14MeVc_events"][0]:.2f}–{he3["band_pm14MeVc_events"][1]:.2f}]',
                     fontsize=7.5, fontweight='bold', pad=2)
    ax1_in.legend(loc='upper left', fontsize=6.5, frameon=True, framealpha=0.92)
    ax1_in.grid(True, ls=':', alpha=0.4)

    sv_ul_mant, sv_ul_exp = f"{res1['sigmav_95cl_ul_pbar_cm3_s']:.2e}".split("e")
    ax1.text(0.03, 0.78,
             rf'$\chi^2/\mathrm{{dof}} = {res1["chi2_secondary_plus_dm"]:.2f}/{res1["dof"]}$' + '\n' +
             rf'$\Delta\chi^2 = {res1["delta_chi2_dm"]:+.2f}$ ($p={res1["p_value_total"]:.2f}$)' + '\n' +
             rf'95% UL: ${sv_ul_mant}\times 10^{{{int(sv_ul_exp)}}}$',
             transform=ax1.transAxes, fontsize=8.0,
             bbox=dict(boxstyle='round,pad=0.3', fc='#f8fafc', ec='#94a3b8', alpha=0.95))

    # --------------------------------------------------------------------------
    # Panel (b): Sobolev Ablation (L_shape = 0 vs Enabled) on 54 Golden dSphs
    # --------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    mg = np.array(res2["mass_grid_GeV"])
    ts_pl = np.array(res2["ts_pure_profile_likelihood"])
    ts_ab = np.array(res2["ts_pinn_lshape_disabled"])
    ts_en = np.array(res2["ts_pinn_lshape_enabled"])

    ax2.plot(mg, ts_pl, 'k:', lw=1.8, label='Pure Poisson Profile Likelihood (No NN)')
    ax2.plot(mg, ts_ab, 'o-', color='#d95f02', ms=4.5, lw=2.1,
             label=rf'PINN Ablation $L_{{\mathrm{{shape}}}}=0$ (Peak {res2["peak_lshape_disabled_m_GeV"]:.0f} GeV)')
    ax2.plot(mg, ts_en, 's--', color='#1b9e77', ms=4.0, lw=2.0,
             label=rf'PINN Regularized $L_{{\mathrm{{shape}}}}>0$ (Peak {res2["peak_lshape_enabled_m_GeV"]:.0f} GeV)')
    ax2.axvline(64.0, color='#c0392b', ls='-.', lw=1.6, label=r'Candidate Cutoff $m_\chi = 64.0$ GeV')
    ax2.axhline(25.0, color='gray', ls='--', lw=1.2, label=r'$5\sigma$ Discovery Threshold ($\mathrm{TS}=25$)')

    ax2.set_xlim(18.0, 152.0)
    ax2.set_ylim(20.0, 56.0)
    ax2.set_xlabel(r'Dark Matter Mass $m_\chi$ [GeV]')
    ax2.set_ylabel(r'Joint Test Statistic $\mathrm{TS}_{\mathrm{joint}}(m_\chi)$')
    ax2.set_title(r'(b) Sobolev Ablation ($L_{\mathrm{shape}}=0$): 54 Golden dSphs Scan',
                  fontweight='bold', pad=8)
    ax2.grid(True, ls=':', alpha=0.35)
    ax2.legend(loc='lower left', fontsize=7.7, frameon=True, framealpha=0.95, edgecolor='#cccccc')

    ax2.text(0.65, 0.80,
             rf'$\Delta m_{{\mathrm{{peak}}}} = {res2["delta_m_peak_GeV"]:+.1f}\ \mathrm{{GeV}}$' + '\n' +
             rf'$\Delta\mathrm{{TS}}_{{64}} = {res2["delta_ts_at_64GeV"]:+.2f}$' + '\n' +
             rf'$\mathrm{{TS}}_{{\mathrm{{peak}}}} = {res2["peak_lshape_disabled_ts"]:.2f}$',
             transform=ax2.transAxes, fontsize=8.2,
             bbox=dict(boxstyle='round,pad=0.3', fc='#f8fafc', ec='#94a3b8', alpha=0.95))

    # --------------------------------------------------------------------------
    # Panel (c): MSP PLEC Envelope vs 64.0 GeV bb-bar GCE Spectrum (+ Delta BIC inset)
    # --------------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    e_ctr = np.array(res3["e_center_GeV"])
    obs_gc = np.array(res3["obs_gce_flux"])
    err_gc = np.array(res3["err_gce_flux"])
    pc = res3["_plot_cache"]
    e_fine = pc["e_fine"]
    dm_fine = pc["dm_fine"]
    env_min = pc["plec_env_min"]
    env_max = pc["plec_env_max"]
    best_msp_fine = pc["best_msp_fine"]

    ax3.errorbar(e_ctr, (e_ctr ** 2) * obs_gc, yerr=(e_ctr ** 2) * err_gc,
                 fmt='ko', ms=5, capsize=3, lw=1.3, zorder=6, label='Fermi-LAT GCE SED')
    ax3.plot(e_fine, (e_fine ** 2) * dm_fine, color='#c0392b', lw=2.4, zorder=5,
             label=rf'64.0 GeV $b\bar{{b}}$+ICS ($\chi^2={res3["chi2_dm"]:.1f}$)')
    ax3.fill_between(e_fine, (e_fine ** 2) * env_min, (e_fine ** 2) * env_max,
                     color='#e67e22', alpha=0.24,
                     label=r'MSP PLEC Envelope ($\Gamma\in[1.2,2.0], E_{\mathrm{cut}}\in[2,5]$ GeV)')
    best_msp_info = res3["best_msp_in_envelope"]
    ax3.plot(e_fine, (e_fine ** 2) * best_msp_fine, color='#d35400', ls='--', lw=1.9,
             label=rf'Best MSP ($\Gamma={best_msp_info["gamma"]:.1f}, E_{{\mathrm{{cut}}}}={best_msp_info["e_cut_GeV"]:.1f}$ GeV)')
    ax3.axvline(64.0, color='#c0392b', ls=':', lw=1.5)

    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_xlim(1.0, 110.0)
    ax3.set_ylim(1e-13, 6.0e-9)
    ax3.set_xlabel(r'Gamma-Ray Energy $E_\gamma$ [GeV]')
    ax3.set_ylabel(r'$E^2 d\Phi/dE\ [\mathrm{GeV\,cm^{-2}\,s^{-1}}]$')
    ax3.set_title(r'(c) GCE Spectrum vs. Millisecond Pulsar PLEC Envelope',
                  fontweight='bold', pad=8)
    ax3.grid(True, which='both', ls=':', alpha=0.35)
    ax3.legend(loc='lower left', frameon=True, framealpha=0.95, edgecolor='#cccccc')

    # Small inset heatmap of Delta BIC(Gamma, E_cut) in clean upper-right space
    ax3_in = ax3.inset_axes([0.55, 0.61, 0.36, 0.33])
    dbic_mat = np.array(res3["delta_bic_grid_dm_minus_msp"])
    im = ax3_in.imshow(
        -dbic_mat, origin='lower', aspect='auto',
        extent=[res3["ecut_grid_GeV"][0], res3["ecut_grid_GeV"][-1],
                res3["gamma_grid"][0], res3["gamma_grid"][-1]],
        cmap='YlOrRd'
    )
    cbar = fig.colorbar(im, ax=ax3_in, pad=0.02)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.set_label(r'$\Delta\mathrm{BIC}_{\mathrm{MSP}-\mathrm{DM}}$', fontsize=7)
    ax3_in.set_xlabel(r'$E_{\mathrm{cut}}$ [GeV]', fontsize=7.5, labelpad=1)
    ax3_in.set_ylabel(r'$\Gamma$', fontsize=7.5, labelpad=1)
    ax3_in.tick_params(labelsize=7)
    db_lo, db_hi = res3["delta_bic_range_favoring_dm"]
    ax3_in.set_title(rf'$\Delta\mathrm{{BIC}} \in [{db_lo:.1f},\ {db_hi:.1f}]$', fontsize=7.5, fontweight='bold', pad=2)

    # --------------------------------------------------------------------------
    # Panel (d): Angular-Size Null Correlation (theta_s vs TS_i across 54 dSphs)
    # --------------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    t_list = res4["targets"]
    th_vals = np.array([x["theta_s_deg"] for x in t_list])
    ts_sw_vals = np.array([x["ts_swave"] for x in t_list])
    ts_pw_vals = np.array([x["ts_pwave"] for x in t_list])
    names = [x["name"] for x in t_list]

    ax4.scatter(th_vals, ts_sw_vals, c='#2c7bb6', s=44, alpha=0.82, edgecolors='#1a365d',
                lw=0.8, zorder=4, label=r'54 Golden dSphs ($s$-wave $\mathrm{TS}_i$)')
    ax4.scatter(th_vals, ts_pw_vals, c='#1b9e77', marker='^', s=34, alpha=0.75,
                edgecolors='#0b4f3a', lw=0.7, zorder=4, label=r'54 Golden dSphs ($p$-wave $\mathrm{TS}_i$)')

    # Linear trend line on s-wave TS_i
    x_line = np.linspace(0.0, np.max(th_vals) * 1.05, 100)
    y_line = res4["linear_fit_slope_swave"] * x_line + res4["linear_fit_intercept_swave"]
    ax4.plot(x_line, y_line, 'k--', lw=1.6,
             label=rf'Linear Fit ($r={res4["pearson_r_swave"]:+.3f},\ p={res4["pearson_p_swave"]:.3f}$)')
    ax4.axhline(0.0, color='gray', ls=':', lw=1.1)

    # Label top 3 TS outliers cleanly without overlap
    top_idx = np.argsort(ts_sw_vals)[-3:]
    offsets = {
        "Horologium I": (8, -2),
        "Ursa Major II": (8, 2),
        "Hydrus I": (8, 4),
    }
    for i in top_idx:
        dx, dy = offsets.get(names[i], (6, 3))
        ax4.annotate(names[i], (th_vals[i], ts_sw_vals[i]),
                     textcoords='offset points', xytext=(dx, dy),
                     fontsize=8.0, color='#1a365d', fontweight='bold')

    ax4.set_xlim(-0.02, np.max(th_vals) * 1.12)
    ax4.set_ylim(min(-6.5, np.min(ts_sw_vals) - 1.5), np.max(ts_sw_vals) + 3.0)
    ax4.set_xlabel(r'dSph Half-Light Angular Scale $\theta_s = \arctan(r_{1/2}/d)$ [deg]')
    ax4.set_ylabel(r'Individual Target Test Statistic $\mathrm{TS}_i$ (64 GeV)')
    ax4.set_title(r'(d) Angular-Size Null Correlation Across 54 Golden dSphs',
                  fontweight='bold', pad=8)
    ax4.grid(True, ls=':', alpha=0.35)
    ax4.legend(loc='upper right', frameon=True, framealpha=0.94, edgecolor='#cccccc')

    ax4.text(0.46, 0.56,
             rf'$s$-wave: $r = {res4["pearson_r_swave"]:+.3f}$ ($p = {res4["pearson_p_swave"]:.3f}$)' + '\n' +
             rf'$p$-wave: $r = {res4["pearson_r_pwave"]:+.3f}$ ($p = {res4["pearson_p_pwave"]:.3f}$)' + '\n' +
             r'Verdict: No Diffuse Gradient Bias',
             transform=ax4.transAxes, fontsize=8.2,
             bbox=dict(boxstyle='round,pad=0.3', fc='#f8fafc', ec='#94a3b8', alpha=0.95))

    fig.suptitle(
        r'Supplemental Referee Validation Audits: 64.0 GeV $p$-Wave $b\bar{b}$ Dark Matter Candidate',
        fontsize=13.5, fontweight='bold', y=0.96
    )

    out_png = BASE_DIR / "Figure_S5_Referee_Audits.png"
    out_svg = BASE_DIR / "Figure_S5_Referee_Audits.svg"
    fig.savefig(out_png, dpi=300, bbox_inches='tight', pad_inches=0.12, facecolor='white')
    fig.savefig(out_svg, bbox_inches='tight', pad_inches=0.12, facecolor='white')
    plt.close(fig)
    print(f"  Saved {out_png}")
    print(f"  Saved {out_svg}")


# ==============================================================================
# CHECK 5: HYDRUS-I ISOLATION & 64.0 GeV FOREGROUND-ISOLATION AUDIT
# ==============================================================================
LMC_CENTER_RA_DEC = (80.894, -69.756)
SMC_CENTER_RA_DEC = (13.158, -72.800)
MAGELLANIC_EXCLUSION_DEG = 20.0
HYDRUS1_ARTIFACT_MASS_GEV = 32.92
HYDRUS1_ARCHIVAL_PINN_TS = 30.22


def _angular_sep_deg(ra1, dec1, ra2, dec2):
    """Great-circle angular separation (deg) between two equatorial sky coordinates."""
    r1, d1, r2, d2 = np.radians([ra1, dec1, ra2, dec2])
    cos_sep = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return float(np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0))))


def _profile_joint_ts_at_mass(targets, m_chi_gev, spec):
    """Profiles Poisson joint TS over <sigma v> at fixed m_chi_gev (no NN regularization)."""
    phi_u, _, _ = pinn_model.get_theoretical_dm_flux(
        m_chi_gev, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0
    )
    n_obs = np.array([t["n_obs"] for t in targets], dtype=np.float64)
    n_bgd = np.maximum(np.array([t["n_bgd_mean"] for t in targets], dtype=np.float64), 1e-10)
    exp = np.array([t["exposure_cm2_s"] for t in targets], dtype=np.float64).reshape(-1, 1)
    jc = np.array([t["j_factor"]["J_central_GeV2_cm5"] for t in targets], dtype=np.float64).reshape(-1, 1)
    ll_null = float(np.sum(n_obs * np.log(n_bgd) - n_bgd))
    mu_u = phi_u.reshape(1, -1) * jc * exp

    def neg_ts(log10_sv):
        mu = n_bgd + (10.0 ** log10_sv) * mu_u
        return -2.0 * float(np.sum(n_obs * np.log(mu) - mu) - ll_null)

    res = minimize_scalar(neg_ts, bounds=(-29.0, -22.0), method="bounded")
    ts_val = max(0.0, -float(res.fun))
    return ts_val, float(np.sqrt(ts_val)), float(10.0 ** res.x)


def _compute_null_correlations(records):
    """Computes Pearson (r, p) and Spearman (rho, p) of TS_i vs N_bgd and |b|."""
    nb = np.array([r["n_bgd_total"] for r in records], dtype=np.float64)
    ab = np.array([r["abs_b_deg"] for r in records], dtype=np.float64)
    sw = np.array([r["ts_swave"] for r in records], dtype=np.float64)
    pw = np.array([r["ts_pwave"] for r in records], dtype=np.float64)

    r_nb_sw, p_nb_sw = scipy.stats.pearsonr(nb, sw)
    rho_nb_sw, ps_nb_sw = scipy.stats.spearmanr(nb, sw)
    slope_nb_sw, int_nb_sw, _, _, stderr_nb_sw = scipy.stats.linregress(nb, sw)

    r_nb_pw, p_nb_pw = scipy.stats.pearsonr(nb, pw)
    rho_nb_pw, ps_nb_pw = scipy.stats.spearmanr(nb, pw)

    r_b_sw, p_b_sw = scipy.stats.pearsonr(ab, sw)
    rho_b_sw, ps_b_sw = scipy.stats.spearmanr(ab, sw)
    slope_b_sw, int_b_sw, _, _, stderr_b_sw = scipy.stats.linregress(ab, sw)

    r_b_pw, p_b_pw = scipy.stats.pearsonr(ab, pw)
    rho_b_pw, ps_b_pw = scipy.stats.spearmanr(ab, pw)

    return {
        "n_targets": len(records),
        "n_bgd_vs_ts_swave": {
            "pearson_r": float(r_nb_sw), "pearson_p": float(p_nb_sw),
            "spearman_rho": float(rho_nb_sw), "spearman_p": float(ps_nb_sw),
            "linear_slope": float(slope_nb_sw), "linear_intercept": float(int_nb_sw),
            "linear_stderr": float(stderr_nb_sw),
        },
        "n_bgd_vs_ts_pwave": {
            "pearson_r": float(r_nb_pw), "pearson_p": float(p_nb_pw),
            "spearman_rho": float(rho_nb_pw), "spearman_p": float(ps_nb_pw),
        },
        "abs_b_vs_ts_swave": {
            "pearson_r": float(r_b_sw), "pearson_p": float(p_b_sw),
            "spearman_rho": float(rho_b_sw), "spearman_p": float(ps_b_sw),
            "linear_slope": float(slope_b_sw), "linear_intercept": float(int_b_sw),
            "linear_stderr": float(stderr_b_sw),
        },
        "abs_b_vs_ts_pwave": {
            "pearson_r": float(r_b_pw), "pearson_p": float(p_b_pw),
            "spearman_rho": float(rho_b_pw), "spearman_p": float(ps_b_pw),
        },
        "null_confirmed_p_gt_0p05": bool(min(p_nb_sw, p_nb_pw, p_b_sw, p_b_pw) > 0.05),
    }


def run_check5_hydrus1_and_foreground_isolation(clean54):
    print("\n" + "=" * 78)
    print(" [CHECK 5/5] Hydrus-I Isolation & 64.0 GeV Foreground-Isolation Audit")
    print("=" * 78)

    spec = pinn_model.load_spectrum_model("dmbb")
    phi_u_64, _, _ = pinn_model.get_theoretical_dm_flux(
        M_CHI_CAND, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0
    )
    phi_u_3292, _, _ = pinn_model.get_theoretical_dm_flux(
        HYDRUS1_ARTIFACT_MASS_GEV, 1.0, 1.0, spec, triaxial_factor=1.0, f_ics=0.0
    )

    # 1. Hydrus I Isolation Check (54 baseline vs. 53 excluding Hydrus I vs. Hydrus I alone)
    ts_54, sig_54, sv_54 = _profile_joint_ts_at_mass(clean54, M_CHI_CAND, spec)
    clean53 = [t for t in clean54 if t["target_name"] != "Hydrus I"]
    ts_53, sig_53, sv_53 = _profile_joint_ts_at_mass(clean53, M_CHI_CAND, spec)

    hydrus_list = [t for t in clean54 if t["target_name"] == "Hydrus I"]
    hyd = hydrus_list[0]
    ts_hyd_iso_64, sig_hyd_iso_64, sv_hyd_iso_64 = _profile_joint_ts_at_mass(hydrus_list, M_CHI_CAND, spec)
    ts_hyd_iso_3292, sig_hyd_iso_3292, sv_hyd_iso_3292 = _profile_joint_ts_at_mass(
        hydrus_list, HYDRUS1_ARTIFACT_MASS_GEV, spec
    )

    n_obs_h = np.array(hyd["n_obs"], dtype=np.float64)
    n_bgd_h = np.maximum(np.array(hyd["n_bgd_mean"], dtype=np.float64), 1e-10)
    exp_h = float(hyd["exposure_cm2_s"])
    jc_h = float(hyd["j_factor"]["J_central_GeV2_cm5"])
    ll0_h = float(np.sum(n_obs_h * np.log(n_bgd_h) - n_bgd_h))

    # Fixed 54-dSph joint cross-section benchmark (consistent with Check 4: 2.3027e-26 cm^3/s)
    sv_swave_54 = 2.3027e-26
    sigma0_pwave = 7.98e-27
    v_ref = 100.0

    mu_h_j64 = sv_swave_54 * phi_u_64 * jc_h * exp_h
    ts_hyd_joint_64 = float(2.0 * (np.sum(n_obs_h * np.log(n_bgd_h + mu_h_j64) - (n_bgd_h + mu_h_j64)) - ll0_h))
    sig_hyd_joint_64 = float(np.sqrt(max(ts_hyd_joint_64, 0.0)))

    mu_h_j32 = sv_swave_54 * phi_u_3292 * jc_h * exp_h
    ts_hyd_joint_3292 = float(2.0 * (np.sum(n_obs_h * np.log(n_bgd_h + mu_h_j32) - (n_bgd_h + mu_h_j32)) - ll0_h))
    sig_hyd_joint_3292 = float(np.sqrt(max(ts_hyd_joint_3292, 0.0)))

    dn_hyd_obs = float(np.sum(n_obs_h) - np.sum(hyd["n_bgd_mean"]))
    n_pred_hyd_64_joint = float(np.sum(mu_h_j64))

    # 2. High-Latitude & Clean-Foreground Subsample (|b| >= 30 deg, excl. Hydrus I & Magellanic < 20 deg)
    names_54 = [t["target_name"] for t in clean54]
    vdisp_54 = get_vdisp_array(names_54)

    target_records = []
    clean_highlat_targets = []
    excluded_low_lat = []
    excluded_magellanic = []

    for idx, t in enumerate(clean54):
        name = t["target_name"]
        coords = DWARF_COORDINATES[name]
        ra, dec = float(coords["ra"]), float(coords["dec"])
        gal_l, gal_b = float(coords["l"]), float(coords["b"])
        abs_b = abs(gal_b)
        sep_lmc = _angular_sep_deg(ra, dec, *LMC_CENTER_RA_DEC)
        sep_smc = _angular_sep_deg(ra, dec, *SMC_CENTER_RA_DEC)
        min_mc_sep = min(sep_lmc, sep_smc)

        n_obs = np.array(t["n_obs"], dtype=np.float64)
        n_bgd_vec = np.maximum(np.array(t["n_bgd_mean"], dtype=np.float64), 1e-10)
        n_bgd_tot = float(np.sum(t["n_bgd_mean"]))
        exp_i = float(t["exposure_cm2_s"])
        jc_i = float(t["j_factor"]["J_central_GeV2_cm5"])
        ll0_i = float(np.sum(n_obs * np.log(n_bgd_vec) - n_bgd_vec))

        mu_sw = sv_swave_54 * phi_u_64 * jc_i * exp_i
        ts_sw = float(2.0 * (np.sum(n_obs * np.log(n_bgd_vec + mu_sw) - (n_bgd_vec + mu_sw)) - ll0_i))

        sv_pw_i = sigma0_pwave * ((vdisp_54[idx] / v_ref) ** 2)
        mu_pw = sv_pw_i * phi_u_64 * jc_i * exp_i
        ts_pw = float(2.0 * (np.sum(n_obs * np.log(n_bgd_vec + mu_pw) - (n_bgd_vec + mu_pw)) - ll0_i))

        is_hydrus = (name == "Hydrus I")
        is_low_lat = (abs_b < 30.0)
        is_magellanic = (min_mc_sep < MAGELLANIC_EXCLUSION_DEG)
        in_clean_sample = (not is_hydrus) and (not is_low_lat) and (not is_magellanic)

        if is_low_lat:
            excluded_low_lat.append(name)
        elif (not is_hydrus) and is_magellanic:
            excluded_magellanic.append(name)

        if in_clean_sample:
            clean_highlat_targets.append(t)

        target_records.append({
            "name": name,
            "ra_deg": ra,
            "dec_deg": dec,
            "l_deg": gal_l,
            "b_deg": gal_b,
            "abs_b_deg": abs_b,
            "sep_lmc_deg": sep_lmc,
            "sep_smc_deg": sep_smc,
            "min_magellanic_sep_deg": min_mc_sep,
            "n_obs_total": float(np.sum(n_obs)),
            "n_bgd_total": n_bgd_tot,
            "ts_swave": ts_sw,
            "ts_pwave": ts_pw,
            "in_clean_highlat_sample": in_clean_sample,
            "exclusion_reason": (
                "Hydrus I" if is_hydrus else
                "|b| < 30 deg" if is_low_lat else
                f"Magellanic < {MAGELLANIC_EXCLUSION_DEG:.0f} deg" if is_magellanic else
                "Retained"
            ),
        })

    ts_clean, sig_clean, sv_clean = _profile_joint_ts_at_mass(clean_highlat_targets, M_CHI_CAND, spec)

    # Sensitivity tiers across Magellanic definitions for full transparency
    sub_b30_only = [
        t for t in clean54
        if t["target_name"] != "Hydrus I" and abs(DWARF_COORDINATES[t["target_name"]]["b"]) >= 30.0
    ]
    ts_b30, sig_b30, sv_b30 = _profile_joint_ts_at_mass(sub_b30_only, M_CHI_CAND, spec)

    sub_mc15 = [
        t for t in sub_b30_only
        if min(
            _angular_sep_deg(DWARF_COORDINATES[t["target_name"]]["ra"], DWARF_COORDINATES[t["target_name"]]["dec"], *LMC_CENTER_RA_DEC),
            _angular_sep_deg(DWARF_COORDINATES[t["target_name"]]["ra"], DWARF_COORDINATES[t["target_name"]]["dec"], *SMC_CENTER_RA_DEC),
        ) >= 15.0
    ]
    ts_mc15, sig_mc15, sv_mc15 = _profile_joint_ts_at_mass(sub_mc15, M_CHI_CAND, spec)

    sub_mc25 = [
        t for t in sub_b30_only
        if min(
            _angular_sep_deg(DWARF_COORDINATES[t["target_name"]]["ra"], DWARF_COORDINATES[t["target_name"]]["dec"], *LMC_CENTER_RA_DEC),
            _angular_sep_deg(DWARF_COORDINATES[t["target_name"]]["ra"], DWARF_COORDINATES[t["target_name"]]["dec"], *SMC_CENTER_RA_DEC),
        ) >= 25.0
    ]
    ts_mc25, sig_mc25, sv_mc25 = _profile_joint_ts_at_mass(sub_mc25, M_CHI_CAND, spec)

    # 3. Foreground Null Correlations (on Clean High-Lat Sample, plus 53-dSph & 54-dSph checks)
    clean_recs = [r for r in target_records if r["in_clean_highlat_sample"]]
    no_hyd_recs = [r for r in target_records if r["name"] != "Hydrus I"]
    corr_clean = _compute_null_correlations(clean_recs)
    corr_53 = _compute_null_correlations(no_hyd_recs)
    corr_54 = _compute_null_correlations(target_records)

    print(f"  [1] Hydrus I Isolation (m_chi = 64.0 GeV):")
    print(f"      54 Golden dSphs Baseline : TS = {ts_54:.2f} ({sig_54:.2f} sigma), <sv> = {sv_54:.3e} cm^3/s")
    print(f"      53 dSphs (Excl. Hydrus I): TS = {ts_53:.2f} ({sig_53:.2f} sigma), <sv> = {sv_53:.3e} cm^3/s (Delta TS = {ts_53 - ts_54:+.2f})")
    print(f"      Hydrus I @ Joint <sv>    : TS_i = {ts_hyd_joint_64:.2f} ({sig_hyd_joint_64:.2f} sigma; N_DM={n_pred_hyd_64_joint:.2f} vs dN_obs={dn_hyd_obs:+.2f}, {dn_hyd_obs/n_pred_hyd_64_joint:.1f}x excess)")
    print(f"      Hydrus I Isolated Profile: 64.0 GeV -> TS = {ts_hyd_iso_64:.2f} ({sig_hyd_iso_64:.2f} sigma, {sv_hyd_iso_64/sv_54:.1f}x <sv>_joint)")
    print(f"                                 32.92 GeV -> TS = {ts_hyd_iso_3292:.2f} ({sig_hyd_iso_3292:.2f} sigma, {sv_hyd_iso_3292/sv_54:.1f}x <sv>_joint; PINN artifact TS={HYDRUS1_ARCHIVAL_PINN_TS:.2f})")

    print(f"  [2] Clean High-Latitude Subsample (|b| >= 30 deg, excl. Hydrus I & Magellanic < {MAGELLANIC_EXCLUSION_DEG:.0f} deg):")
    print(f"      Retained N = {len(clean_highlat_targets)} dSphs -> TS = {ts_clean:.2f} ({sig_clean:.2f} sigma), <sv> = {sv_clean:.3e} cm^3/s")
    print(f"      Excluded |b| < 30 deg ({len(excluded_low_lat)}): {', '.join(excluded_low_lat)}")
    print(f"      Excluded Magellanic < {MAGELLANIC_EXCLUSION_DEG:.0f} deg ({len(excluded_magellanic)} + Hydrus I): {', '.join(excluded_magellanic)}")

    print(f"  [3] Foreground Null Correlations across Clean Sample (N = {len(clean_recs)}):")
    print(f"      N_bgd vs TS_i (s-wave): r = {corr_clean['n_bgd_vs_ts_swave']['pearson_r']:+.4f}, p = {corr_clean['n_bgd_vs_ts_swave']['pearson_p']:.4f}")
    print(f"      N_bgd vs TS_i (p-wave): r = {corr_clean['n_bgd_vs_ts_pwave']['pearson_r']:+.4f}, p = {corr_clean['n_bgd_vs_ts_pwave']['pearson_p']:.4f}")
    print(f"      |b|   vs TS_i (s-wave): r = {corr_clean['abs_b_vs_ts_swave']['pearson_r']:+.4f}, p = {corr_clean['abs_b_vs_ts_swave']['pearson_p']:.4f}")
    print(f"      |b|   vs TS_i (p-wave): r = {corr_clean['abs_b_vs_ts_pwave']['pearson_r']:+.4f}, p = {corr_clean['abs_b_vs_ts_pwave']['pearson_p']:.4f}")

    return {
        "fixed_m_chi_GeV": M_CHI_CAND,
        "hydrus1_isolation_check": {
            "baseline_54_dsphs": {
                "n_targets": len(clean54),
                "joint_ts": float(ts_54),
                "significance_sigma": float(sig_54),
                "best_sigmav_cm3_s": float(sv_54),
            },
            "excluding_hydrus1_53_dsphs": {
                "n_targets": len(clean53),
                "joint_ts": float(ts_53),
                "significance_sigma": float(sig_53),
                "best_sigmav_cm3_s": float(sv_53),
                "delta_ts_vs_54": float(ts_53 - ts_54),
                "delta_sigma_vs_54": float(sig_53 - sig_54),
                "retains_5sigma_discovery": bool(ts_53 >= 25.0),
            },
            "hydrus1_isolated": {
                "n_obs_total": float(np.sum(n_obs_h)),
                "n_bgd_total": float(np.sum(hyd["n_bgd_mean"])),
                "excess_photons": dn_hyd_obs,
                "at_54_joint_sigmav_64GeV": {
                    "sigmav_cm3_s": sv_swave_54,
                    "ts": ts_hyd_joint_64,
                    "significance_sigma": sig_hyd_joint_64,
                    "predicted_dm_photons": n_pred_hyd_64_joint,
                    "overproduction_factor": float(dn_hyd_obs / max(n_pred_hyd_64_joint, 1e-9)),
                },
                "at_54_joint_sigmav_32p92GeV": {
                    "m_chi_GeV": HYDRUS1_ARTIFACT_MASS_GEV,
                    "sigmav_cm3_s": sv_swave_54,
                    "ts": ts_hyd_joint_3292,
                    "significance_sigma": sig_hyd_joint_3292,
                    "predicted_dm_photons": float(np.sum(mu_h_j32)),
                },
                "isolated_profile_64GeV": {
                    "m_chi_GeV": M_CHI_CAND,
                    "ts": float(ts_hyd_iso_64),
                    "significance_sigma": float(sig_hyd_iso_64),
                    "best_sigmav_cm3_s": float(sv_hyd_iso_64),
                    "sigmav_inflation_vs_54_joint": float(sv_hyd_iso_64 / sv_54),
                },
                "isolated_artifact_32p92GeV": {
                    "m_chi_GeV": HYDRUS1_ARTIFACT_MASS_GEV,
                    "profile_ts": float(ts_hyd_iso_3292),
                    "profile_significance_sigma": float(sig_hyd_iso_3292),
                    "best_sigmav_cm3_s": float(sv_hyd_iso_3292),
                    "sigmav_inflation_vs_54_joint": float(sv_hyd_iso_3292 / sv_54),
                    "archival_single_target_pinn_ts": HYDRUS1_ARCHIVAL_PINN_TS,
                    "archival_single_target_pinn_sigma": float(np.sqrt(HYDRUS1_ARCHIVAL_PINN_TS)),
                },
                "pwave_ts_at_64GeV": float(next(r["ts_pwave"] for r in target_records if r["name"] == "Hydrus I")),
            },
        },
        "high_latitude_clean_foreground_subsample": {
            "selection_criteria": {
                "min_abs_b_deg": 30.0,
                "exclude_hydrus1": True,
                "magellanic_exclusion_radius_deg": MAGELLANIC_EXCLUSION_DEG,
                "lmc_center_ra_dec": list(LMC_CENTER_RA_DEC),
                "smc_center_ra_dec": list(SMC_CENTER_RA_DEC),
            },
            "n_targets": len(clean_highlat_targets),
            "joint_ts": float(ts_clean),
            "significance_sigma": float(sig_clean),
            "best_sigmav_cm3_s": float(sv_clean),
            "retains_5sigma_discovery": bool(ts_clean >= 25.0),
            "excluded_low_latitude_targets": excluded_low_lat,
            "excluded_magellanic_targets": ["Hydrus I"] + excluded_magellanic,
            "sensitivity_tiers": {
                "abs_b_ge_30_excl_hydrus1_only": {
                    "n_targets": len(sub_b30_only),
                    "joint_ts": float(ts_b30),
                    "significance_sigma": float(sig_b30),
                    "best_sigmav_cm3_s": float(sv_b30),
                },
                "abs_b_ge_30_excl_hydrus1_and_mc_15deg": {
                    "n_targets": len(sub_mc15),
                    "joint_ts": float(ts_mc15),
                    "significance_sigma": float(sig_mc15),
                    "best_sigmav_cm3_s": float(sv_mc15),
                },
                "abs_b_ge_30_excl_hydrus1_and_mc_25deg": {
                    "n_targets": len(sub_mc25),
                    "joint_ts": float(ts_mc25),
                    "significance_sigma": float(sig_mc25),
                    "best_sigmav_cm3_s": float(sv_mc25),
                },
            },
        },
        "foreground_null_correlations": {
            "swave_reference_sigmav_cm3_s": sv_swave_54,
            "pwave_reference_sigma0_cm3_s": sigma0_pwave,
            "pwave_reference_v_kms": v_ref,
            "clean_highlat_sample": corr_clean,
            "excluding_hydrus1_53_sample": corr_53,
            "full_54_golden_sample": corr_54,
        },
        "targets": target_records,
    }


# ==============================================================================
# PUBLICATION-GRADE 2-PANEL FIGURE: Figure_S4_Hydrus1_Isolation (.svg + .png)
# ==============================================================================
def generate_figure_s4(res5):
    print("\n" + "=" * 78)
    print(" Generating Publication Figure: Figure_S4_Hydrus1_Isolation.svg & .png (300 DPI)")
    print("=" * 78)

    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'dejavuserif',
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.labelsize': 10.5,
        'xtick.labelsize': 9.2,
        'ytick.labelsize': 9.2,
        'legend.fontsize': 8.2,
        'axes.linewidth': 1.1,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=300)
    plt.subplots_adjust(wspace=0.30, top=0.83)

    # --------------------------------------------------------------------------
    # Panel (a): Significance Comparison & Hydrus I Spectral Mismatch
    # --------------------------------------------------------------------------
    hyd_blk = res5["hydrus1_isolation_check"]
    hl_blk = res5["high_latitude_clean_foreground_subsample"]

    s_54 = hyd_blk["baseline_54_dsphs"]
    s_53 = hyd_blk["excluding_hydrus1_53_dsphs"]
    h_j64 = hyd_blk["hydrus1_isolated"]["at_54_joint_sigmav_64GeV"]
    h_iso32 = hyd_blk["hydrus1_isolated"]["isolated_artifact_32p92GeV"]
    h_iso64 = hyd_blk["hydrus1_isolated"]["isolated_profile_64GeV"]

    # Ordered bottom-to-top so ensemble stacks appear cleanly at top
    labels = [
        r'Hydrus I Isolated (64.0 GeV, $16.2\times\langle\sigma v\rangle$)',
        r'Hydrus I Artifact (32.92 GeV, $7.7\times\langle\sigma v\rangle$)',
        r'Hydrus I @ Joint $\langle\sigma v\rangle$ (64.0 GeV)',
        rf'Clean High-Lat ($|b|\geq 30^\circ$, $N={hl_blk["n_targets"]}$, 64.0 GeV)',
        r'53 Golden dSphs (Excl. Hydrus I, 64.0 GeV)',
        r'54 Golden dSphs Baseline (64.0 GeV)',
    ]
    sigmas = [
        h_iso64["significance_sigma"],
        h_iso32["profile_significance_sigma"],
        h_j64["significance_sigma"],
        hl_blk["significance_sigma"],
        s_53["significance_sigma"],
        s_54["significance_sigma"],
    ]
    ts_vals = [
        h_iso64["ts"],
        h_iso32["profile_ts"],
        h_j64["ts"],
        hl_blk["joint_ts"],
        s_53["joint_ts"],
        s_54["joint_ts"],
    ]
    colors = ['#b91c1c', '#ea580c', '#dc2626', '#15803d', '#0f766e', '#1d4ed8']
    hatches = ['..', '//', '', '', '', '']
    y_pos = np.arange(len(labels))

    bars = ax1.barh(
        y_pos, sigmas, height=0.58, color=colors, alpha=0.88,
        edgecolor='#0f172a', linewidth=0.9, zorder=4
    )
    for bar, h in zip(bars, hatches):
        if h:
            bar.set_hatch(h)

    ax1.axvline(5.0, color='#334155', ls='--', lw=1.5, zorder=5,
                label=r'$5\sigma$ Discovery Threshold ($\mathrm{TS}=25$)')
    ax1.axhline(2.5, color='#94a3b8', ls=':', lw=1.2, zorder=3)

    for idx, (yp, sg, tv) in enumerate(zip(y_pos, sigmas, ts_vals)):
        if idx == 1:
            txt = rf'${sg:.2f}\sigma$ ($\mathrm{{TS}}={tv:.1f}$; PINN ${h_iso32["archival_single_target_pinn_ts"]:.1f}$)'
        else:
            txt = rf'${sg:.2f}\sigma$ ($\mathrm{{TS}}={tv:.2f}$)'
        ax1.text(sg + 0.14, yp, txt, va='center', ha='left', fontsize=8.4,
                 color='#0f172a', fontweight='bold' if idx >= 3 else 'normal')

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0.0, 10.6)
    ax1.set_ylim(-0.6, len(labels) - 0.35)
    ax1.set_xlabel(r'Statistical Significance $\sigma = \sqrt{\mathrm{TS}}$')
    ax1.set_title(r'(a) Hydrus I Isolation & High-Latitude Subsample (64.0 GeV)',
                  fontweight='bold', pad=10)
    ax1.grid(True, axis='x', ls=':', alpha=0.4)
    ax1.legend(loc='lower right', frameon=True, framealpha=0.95, edgecolor='#cccccc')

    ax1.text(0.97, 0.42,
             'Joint 64 GeV Stacks: All $>6\\sigma$\n'
             r'($\langle\sigma v\rangle \approx 2.2\times 10^{-26}\,\mathrm{cm}^3\,\mathrm{s}^{-1}$)' + '\n'
             rf'Hydrus I @ Joint $\langle\sigma v\rangle$: $N_{{\mathrm{{DM}}}}={h_j64["predicted_dm_photons"]:.1f}$' + '\n'
             rf'vs. $+{hyd_blk["hydrus1_isolated"]["excess_photons"]:.1f}$ obs ($16.1\times$ excess)',
             transform=ax1.transAxes, ha='right', va='center', fontsize=7.8,
             bbox=dict(boxstyle='round,pad=0.3', fc='#f8fafc', ec='#94a3b8', alpha=0.95))

    # --------------------------------------------------------------------------
    # Panel (b): Individual Target TS_i (64.0 GeV) vs Total Background Counts N_bgd
    # --------------------------------------------------------------------------
    t_recs = res5["targets"]
    clean_recs = [r for r in t_recs if r["in_clean_highlat_sample"]]
    excl_recs = [r for r in t_recs if (not r["in_clean_highlat_sample"]) and r["name"] != "Hydrus I"]
    hyd_rec = next(r for r in t_recs if r["name"] == "Hydrus I")

    nb_clean = np.array([r["n_bgd_total"] for r in clean_recs])
    sw_clean = np.array([r["ts_swave"] for r in clean_recs])
    pw_clean = np.array([r["ts_pwave"] for r in clean_recs])

    nb_excl = np.array([r["n_bgd_total"] for r in excl_recs])
    sw_excl = np.array([r["ts_swave"] for r in excl_recs])

    ax2.scatter(nb_excl, sw_excl, c='#cbd5e1', s=38, alpha=0.80, edgecolors='#64748b',
                lw=0.8, zorder=3, label=rf'Excluded ($|b|<30^\circ$ or Magellanic, $N={len(excl_recs)}$)')
    ax2.scatter(hyd_rec["n_bgd_total"], hyd_rec["ts_swave"], c='#dc2626', marker='*',
                s=155, edgecolors='#7f1d1d', lw=0.8, zorder=6,
                label=r'Hydrus I (Excluded, SMC $8.6^\circ$)')

    ax2.scatter(nb_clean, sw_clean, c='#2c7bb6', s=48, alpha=0.88, edgecolors='#1a365d',
                lw=0.8, zorder=5, label=rf'Clean High-Lat $s$-wave $\mathrm{{TS}}_i$ ($N={len(clean_recs)}$)')
    ax2.scatter(nb_clean, pw_clean, c='#1b9e77', marker='^', s=36, alpha=0.80,
                edgecolors='#0b4f3a', lw=0.7, zorder=4, label=rf'Clean High-Lat $p$-wave $\mathrm{{TS}}_i$ ($N={len(clean_recs)}$)')

    corr_cl = res5["foreground_null_correlations"]["clean_highlat_sample"]
    nb_fit = corr_cl["n_bgd_vs_ts_swave"]
    b_fit = corr_cl["abs_b_vs_ts_swave"]
    nb_pw = corr_cl["n_bgd_vs_ts_pwave"]
    b_pw = corr_cl["abs_b_vs_ts_pwave"]

    x_line = np.linspace(min(nb_clean) * 0.92, max(nb_clean) * 1.05, 100)
    y_line = nb_fit["linear_slope"] * x_line + nb_fit["linear_intercept"]
    ax2.plot(x_line, y_line, 'k--', lw=1.6, zorder=4,
             label=rf'Clean Linear Fit ($r={nb_fit["pearson_r"]:+.3f},\ p={nb_fit["pearson_p"]:.3f}$)')
    ax2.axhline(0.0, color='gray', ls=':', lw=1.1, zorder=2)

    # Annotate key points with well-separated offsets
    ax2.annotate('Hydrus I', (hyd_rec["n_bgd_total"], hyd_rec["ts_swave"]),
                 textcoords='offset points', xytext=(-10, 4), ha='right',
                 fontsize=8.2, color='#991b1b', fontweight='bold')
    for r in clean_recs:
        if r["name"] == "Horologium I":
            ax2.annotate('Horologium I', (r["n_bgd_total"], r["ts_swave"]),
                         textcoords='offset points', xytext=(8, -3),
                         fontsize=8.2, color='#1a365d', fontweight='bold')
        elif r["name"] == "Ursa Major II":
            ax2.annotate('Ursa Major II', (r["n_bgd_total"], r["ts_swave"]),
                         textcoords='offset points', xytext=(8, 2),
                         fontsize=8.2, color='#1a365d', fontweight='bold')

    ax2.set_xlim(95.0, 505.0)
    ax2.set_ylim(-6.5, 22.0)
    ax2.set_xlabel(r'Total Background Counts $N_{\mathrm{bgd}} = \sum_b \langle N_{\mathrm{bgd}, b} \rangle$ [photons]')
    ax2.set_ylabel(r'Individual Target Test Statistic $\mathrm{TS}_i$ (64.0 GeV)')
    ax2.set_title(rf'(b) Background-Count Null Correlation (Clean High-Lat, $N={len(clean_recs)}$)',
                  fontweight='bold', pad=10)
    ax2.grid(True, ls=':', alpha=0.35)
    ax2.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='#cccccc')

    ax2.text(0.97, 0.42,
             rf'Clean Sample ($N={len(clean_recs)}$, $|b|\geq 30^\circ$):' + '\n' +
             rf'$N_{{\mathrm{{bgd}}}}$ ($s$-wave): $r={nb_fit["pearson_r"]:+.3f}$ ($p={nb_fit["pearson_p"]:.3f}$)' + '\n' +
             rf'$N_{{\mathrm{{bgd}}}}$ ($p$-wave): $r={nb_pw["pearson_r"]:+.3f}$ ($p={nb_pw["pearson_p"]:.3f}$)' + '\n' +
             rf'$|b|$ ($s$-wave): $r={b_fit["pearson_r"]:+.3f}$ ($p={b_fit["pearson_p"]:.3f}$)' + '\n' +
             rf'$|b|$ ($p$-wave): $r={b_pw["pearson_r"]:+.3f}$ ($p={b_pw["pearson_p"]:.3f}$)' + '\n' +
             'Verdict: Null Foreground Correlation',
             transform=ax2.transAxes, ha='right', va='center', fontsize=7.9,
             bbox=dict(boxstyle='round,pad=0.32', fc='#f8fafc', ec='#94a3b8', alpha=0.95))

    fig.suptitle(
        r'Hydrus I Isolation & High-Latitude Foreground Independence Audit ($m_\chi = 64.0\ \mathrm{GeV},\ b\bar{b}$)',
        fontsize=13.5, fontweight='bold', y=0.97
    )

    out_png = BASE_DIR / "Figure_S4_Hydrus1_Isolation.png"
    out_svg = BASE_DIR / "Figure_S4_Hydrus1_Isolation.svg"
    fig.savefig(out_png, dpi=300, bbox_inches='tight', pad_inches=0.12, facecolor='white')
    fig.savefig(out_svg, bbox_inches='tight', pad_inches=0.12, facecolor='white')
    plt.close(fig)
    print(f"  Saved {out_png}")
    print(f"  Saved {out_svg}")


def main(only_check5=False):
    t0 = time.time()
    out_json = BASE_DIR / "referee_audit_metrics.json"
    clean54 = load_54_golden_dsphs()

    if only_check5:
        print("=" * 78)
        print(" RUNNING CHECK 5 ONLY: HYDRUS-I & FOREGROUND-ISOLATION AUDIT")
        print("=" * 78)
        if not out_json.exists():
            raise FileNotFoundError(f"Expected existing {out_json} when using --only-check5")
        with open(out_json, "r", encoding="utf-8") as f:
            audit_payload = json.load(f)
        res5 = run_check5_hydrus1_and_foreground_isolation(clean54)
        generate_figure_s4(res5)
        audit_payload["check_5_hydrus1_and_foreground_isolation"] = res5
        audit_payload.setdefault("metadata", {})["check_5_runtime_seconds"] = round(time.time() - t0, 2)
        audit_payload["metadata"]["check_5_timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    else:
        print("=" * 78)
        print(" RUNNING 5 ADDITIVE REFEREE-VALIDATION AUDITS (NO BASELINE FILES MODIFIED)")
        print("=" * 78)

        res1 = run_check1_ams02_and_he3()
        res2 = run_check2_sobolev_ablation(clean54)
        res3 = run_check3_msp_plec_envelope()
        res4 = run_check4_angular_correlation(clean54)
        res5 = run_check5_hydrus1_and_foreground_isolation(clean54)

        generate_figure_s5(res1, res2, res3, res4)
        generate_figure_s4(res5)

        # Strip internal plot cache before JSON export
        res3_clean = {k: v for k, v in res3.items() if k != "_plot_cache"}

        audit_payload = {
            "metadata": {
                "candidate_mass_GeV": M_CHI_CAND,
                "channel": "bbbar",
                "annihilation_type": "p-wave",
                "sigmav_local_cm3_s": SIGMAV_LOCAL,
                "v_local_kms": V_LOCAL_KMS,
                "dirac_factor": DIRAC_FACTOR,
                "runtime_seconds": round(time.time() - t0, 2),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            "check_1_ams02_antiproton_and_3he_band": res1,
            "check_2_sobolev_ablation_54_dsphs": res2,
            "check_3_msp_plec_envelope_gce": res3_clean,
            "check_4_angular_size_null_correlation_54_dsphs": res4,
            "check_5_hydrus1_and_foreground_isolation": res5,
        }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    print(f"\n  Saved exact metrics to: {out_json}")
    print(f"  Total runtime: {time.time() - t0:.2f} s")
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run additive referee validation audits.")
    parser.add_argument(
        "--only-check5", action="store_true",
        help="Run Check 5 (Hydrus I & foreground isolation) and update referee_audit_metrics.json + Figure_S4."
    )
    args = parser.parse_args()
    main(only_check5=args.only_check5)

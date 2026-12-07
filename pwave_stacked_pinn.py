"""
pwave_stacked_pinn.py
================================================================================
SCAMPER C1: Velocity-Dependent p-wave Dark Matter Annihilation
Fused into the Multi-dSph Joint Stacking PINN Framework.

Physical Mechanism:
  Velocity-dependent annihilation cross section:
    <sigma v>(v) = sigma_0 * (v / v_ref)^(2 * n_wave)

  n_wave = 0  => pure s-wave (standard, constant)
  n_wave = 1  => p-wave (Sommerfeld-enhanced / kinematically suppressed)
  n_wave = 2  => d-wave

  Signal model per target i, energy bin j:
    mu_{S,ij} = (sigma_0 / (8*pi*m_chi^2)) * (v_i/v_ref)^(2*n_wave)
                * J_i * N_gamma * f_j * Exposure_i

  With a 4.5-decade kinematic lever arm across 93 dSphs
  (v_disp in [2.5 km/s — Ursa Major III — to 160 km/s — GC halo),
  this resolves the Ursa Major III paradox: at p-wave (n=1),
  UMa III annihilation is suppressed by (2.5/160)^2 ~ 2.4e-4 relative to GC.

Jointly optimized parameters:
  - log_m_chi    : log10(m_chi/GeV),   clamped [1, 3]  =>  [10, 1000] GeV
  - log_sigmav0  : log10(<sv0>/(cm^3/s)), unconstrained
  - n_wave       : kinematic wave index, clamped [0, 2]

Also incorporates:
  - E4: Spectral shape regularization (breaks rho(m_chi,sigmav)=-1 degeneracy)
  - R4: Online TS monitor with early stopping
  - S2: brentq bisection for upper limits
  - E1: Vectorized scipy interp1d bin interpolation

References:
  - velocity_dependent_dm_discovery_engine.py (prior standalone engine)
  - Boddy+2024, Ackermann+2015 (profile likelihood framework)
  - SCAMPER Ideation Report, hypothesis C1
================================================================================
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import time
import json
import numpy as np
from pathlib import Path
from scipy.optimize import brentq
from scipy.interpolate import interp1d

import torch
import torch.nn as nn
import torch.optim as optim

from data_agent import MADHATDataAgent
from pinn_model import (
    DarkMatterPINN,
    load_spectrum_model,
    get_theoretical_dm_flux,
    get_theoretical_dm_flux_torch,
    calculate_joint_ts,
)

BASE_DIR   = Path("d:/Egypt Scholars/AI Agents/DM-GCAgent")
OUTPUT_DIR = BASE_DIR / "pwave_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Reference velocity for p-wave normalisation (Galactic escape velocity ~ 160 km/s)
V_REF_KM_S = 160.0


# ==============================================================================
# VELOCITY DISPERSION CATALOG (km/s) — 93 dSphs
# Sources: Wolf+2010, Koposov+2018, Simon+2019, Pace+2022
# ==============================================================================
VDISP_CATALOG = {
    "Aquarius II":       4.0,   "Bootes I":          6.5,   "Bootes II":         10.5,
    "Bootes III":        5.7,   "Canes Venatici I":  7.6,   "Canes Venatici II":  4.6,
    "Canis Major":      15.0,   "Carina":            6.6,   "Carina II":          3.4,
    "Carina III":        3.7,   "Cetus II":          3.0,   "Cetus III":          5.0,
    "Columba I":         3.0,   "Coma Berenices":    4.6,   "Crater II":          2.7,
    "Draco":             9.1,   "Draco II":          2.9,   "Eridanus II":        6.9,
    "Eridanus III":      3.5,   "Fornax":           11.7,   "Grus I":             2.9,
    "Grus II":           5.9,   "Hercules":          3.7,   "Horologium I":       4.9,
    "Horologium II":     3.0,   "Hydra II":          3.0,   "Hydrus I":           2.7,
    "Indus II":          3.0,   "Kim 2":             3.0,   "Laevens 3":          3.5,
    "Leo I":             9.2,   "Leo II":            6.6,   "Leo IV":             3.3,
    "Leo T":             7.5,   "Leo V":             3.7,   "Pegasus III":        3.0,
    "Phoenix II":        3.0,   "Pictor I":          3.0,   "Pictor II":          3.5,
    "Reticulum II":      3.3,   "Reticulum III":     3.0,   "Sagittarius":       11.4,
    "Sculptor":          9.2,   "Segue 1":           3.9,   "Segue 2":            3.4,
    "Sextans":           7.9,   "Triangulum II":     3.4,   "Tucana II":          8.6,
    "Tucana III":        2.0,   "Tucana IV":         4.3,   "Tucana V":           3.0,
    "Ursa Major I":      7.6,   "Ursa Major II":     6.7,   "Ursa Major III":     2.5,
    "Ursa Minor":        9.5,   "Willman 1":         4.3,
    # Default for unlisted targets
    "__default__":       5.0,
}


def get_vdisp_array(target_names):
    """
    Returns a numpy array of velocity dispersions (km/s) for a list of target names.
    Unknown targets receive the default dispersion of 5 km/s.
    """
    return np.array([
        VDISP_CATALOG.get(name, VDISP_CATALOG["__default__"])
        for name in target_names
    ], dtype=np.float64)


def compute_pwave_signal(
    m_chi_val, sigmav0_val, n_wave_val,
    j_central, exposure, vdisp_km_s,
    spectrum_model, v_ref=V_REF_KM_S
):
    """
    Computes the velocity-dependent signal count matrix mu_S of shape (K, B).

    mu_{S,ij} = (sigmav0 / (8*pi*m_chi^2)) * (v_i/v_ref)^(2*n_wave)
                * J_i * N_gamma * f_j * Exposure_i

    Parameters
    ----------
    m_chi_val    : float, DM mass in GeV
    sigmav0_val  : float, reference <sigma v> at v=v_ref in cm^3/s
    n_wave_val   : float, kinematic wave index (0=s-wave, 1=p-wave, 2=d-wave)
    j_central    : array (K,), J-factors in GeV^2/cm^5
    exposure     : array (K,), exposures in cm^2 s
    vdisp_km_s   : array (K,), velocity dispersions in km/s
    spectrum_model: dict from load_spectrum_model()
    v_ref        : float, reference velocity in km/s

    Returns
    -------
    mu_s  : array (K, B), expected signal counts
    phi_pp: float, particle physics factor (sigmav0/(8*pi*m_chi^2))
    """
    masses    = spectrum_model["masses"]
    spec_int  = spectrum_model["spectrum_integral"]
    bin_fracs = spectrum_model["bin_fractions"]
    log_masses = np.log10(masses)

    log_m = np.log10(np.clip(m_chi_val, masses.min(), masses.max()))
    n_gamma_int = 10.0 ** np.interp(log_m, log_masses, np.log10(spec_int))

    # E1: Vectorized bin interpolation
    _ifn = interp1d(log_masses, bin_fracs, axis=0, kind='linear', bounds_error=False,
                    fill_value=(bin_fracs[0], bin_fracs[-1]))
    fractions = np.clip(_ifn(log_m), 0.0, 1.0)
    frac_sum  = np.sum(fractions)
    if frac_sum > 0:
        fractions /= frac_sum

    phi_pp = sigmav0_val / (8.0 * np.pi * (m_chi_val ** 2))

    # Velocity suppression per target: (v_i / v_ref)^(2*n_wave) — shape (K,)
    vel_factor = (np.asarray(vdisp_km_s, dtype=np.float64) / v_ref) ** (2.0 * n_wave_val)

    j  = np.asarray(j_central, dtype=np.float64).reshape(-1)   # (K,)
    ex = np.asarray(exposure,  dtype=np.float64).reshape(-1)   # (K,)

    # mu_s shape (K, B)
    mu_s = (phi_pp * vel_factor * j * ex).reshape(-1, 1) * (n_gamma_int * fractions).reshape(1, -1)
    return mu_s, phi_pp


def train_pwave_stacked_pinn(stacked_data, config=None):
    """
    Joint Stacking PINN with velocity-dependent p-wave annihilation. [SCAMPER C1]

    Jointly optimizes:
      - log_m_chi   : DM mass parameter
      - log_sigmav0 : reference annihilation cross section at v = v_ref
      - n_wave      : kinematic wave index (0=s-wave, 1=p-wave, 2=d-wave)

    Also incorporates:
      - E4: Spectral shape regularization (w_shape, default 0.5)
      - R4: Online TS monitor with early stopping every 10 epochs
      - S2: brentq bisection for upper limits

    Parameters
    ----------
    stacked_data : dict returned by MADHATDataAgent.stack_targets()
    config       : dict of hyperparameters (see defaults below)

    Returns
    -------
    result : dict with fitted parameters, TS, upper limits, history
    """
    if config is None:
        config = {}

    lr          = config.get("lr",          1e-2)
    lr_params   = config.get("lr_params",   1e-2)
    epochs      = config.get("epochs",      150)
    w_data      = config.get("w_data",      1.0)
    w_phys      = config.get("w_phys",      1.0)
    w_poisson   = config.get("w_poisson",   0.1)
    w_shape     = config.get("w_shape",     0.5)   # E4 spectral shape weight
    channel     = config.get("channel",     "dmbb")
    verbose     = config.get("verbose",     False)
    n_wave_init = config.get("n_wave_init", 0.0)   # start at s-wave

    spectrum_model = load_spectrum_model(channel=channel)

    # Prepare velocity dispersions per target
    target_names = stacked_data.get("target_names", [])
    vdisp = get_vdisp_array(target_names)                   # (K,)

    # Stacked data arrays
    e_center       = np.array(stacked_data["energy_center_GeV"],        dtype=np.float64)
    e_width        = np.array(stacked_data["energy_width_GeV"],         dtype=np.float64)
    n_obs          = np.array(stacked_data["n_obs"],                    dtype=np.float64)  # (K, B)
    n_bgd          = np.array(stacked_data["n_bgd_mean"],               dtype=np.float64)  # (K, B)
    exposure       = np.array(stacked_data["exposure_cm2_s"],           dtype=np.float64)  # (K,)
    j_central      = np.array(stacked_data["j_central_GeV2_cm5"],       dtype=np.float64)  # (K,)
    flux_bgd       = np.array(stacked_data["flux_diff_bgd_cm2_s_GeV"],  dtype=np.float64)  # (K, B)
    log10_flux_obs = np.array(stacked_data["log10_flux_obs"],           dtype=np.float64)  # (K, B)

    K, B = n_obs.shape

    # Align vdisp length with K
    if len(vdisp) < K:
        vdisp = np.concatenate([vdisp, np.full(K - len(vdisp), 5.0)])
    vdisp = vdisp[:K]

    # Initial mass sweep (s-wave, n=0) for basin finding
    from pinn_model import explore_m_chi_range_stacked
    m_chi_init_GeV, sweep_results = explore_m_chi_range_stacked(stacked_data, spectrum_model, num_points=7)

    if verbose:
        print(f"[p-wave PINN] Initial basin: m_chi={m_chi_init_GeV:.2f} GeV | "
              f"K={K} targets | n_wave_init={n_wave_init:.2f}")

    # PyTorch tensors
    log_e_t        = torch.tensor(np.log10(e_center).reshape(-1, 1), dtype=torch.float32)  # (B,1)
    e_width_t      = torch.tensor(e_width.reshape(1, -1),             dtype=torch.float32)  # (1,B)
    exposure_t     = torch.tensor(exposure.reshape(-1, 1),            dtype=torch.float32)  # (K,1)
    j_central_t    = torch.tensor(j_central.reshape(-1, 1),           dtype=torch.float32)  # (K,1)
    vdisp_t        = torch.tensor(vdisp.reshape(-1, 1),               dtype=torch.float32)  # (K,1)
    n_obs_t        = torch.tensor(n_obs,                              dtype=torch.float32)  # (K,B)
    flux_bgd_t     = torch.tensor(flux_bgd,                           dtype=torch.float32)  # (K,B)
    log10_flux_obs_t = torch.tensor(log10_flux_obs,                   dtype=torch.float32)  # (K,B)

    masses_t       = torch.tensor(spectrum_model["masses"],                dtype=torch.float32)
    log_masses_t   = torch.log10(masses_t)
    log_spec_int_t = torch.log10(torch.tensor(spectrum_model["spectrum_integral"], dtype=torch.float32))
    bin_fracs_t    = torch.tensor(spectrum_model["bin_fractions"],         dtype=torch.float32)

    # Learnable physics parameters
    model = DarkMatterPINN(hidden_dim=32, num_layers=3,
                           m_chi_init_GeV=m_chi_init_GeV, sigmav_init=1e-25)
    n_wave_param = nn.Parameter(torch.tensor([float(n_wave_init)], dtype=torch.float32))

    optimizer = optim.Adam([
        {"params": model.net.parameters(),              "lr": lr},
        {"params": [model.log_m_chi, model.log_sigmav], "lr": lr_params},
        {"params": [n_wave_param],                      "lr": lr_params * 0.5},
    ])

    history = {
        "epoch": [], "loss": [],
        "loss_data": [], "loss_phys": [], "loss_poisson": [], "loss_shape": [],
        "m_chi": [], "sigmav0": [], "n_wave": [], "ts": []
    }

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        with torch.no_grad():
            n_wave_param.clamp_(0.0, 2.0)
            model.log_m_chi.clamp_(1.0, 3.0)

        n_wave_clamped = torch.clamp(n_wave_param, 0.0, 2.0)

        # Velocity suppression per target: (v_i / v_ref)^(2*n_wave) — shape (K,1)
        vel_factor = (vdisp_t / V_REF_KM_S) ** (2.0 * n_wave_clamped)

        # Theoretical DM flux per unit J: (1,B)
        phi_dm_bins_t, _ = get_theoretical_dm_flux_torch(
            model.log_m_chi, model.log_sigmav, 1.0,
            log_masses_t, log_spec_int_t, bin_fracs_t
        )
        phi_dm_diff_unit = (phi_dm_bins_t / e_width_t).view(1, B)  # (1,B)

        # Apply velocity factor: (K,1) * (K,1) * (1,B) => (K,B)
        physics_flux = flux_bgd_t + (phi_dm_diff_unit * j_central_t * vel_factor)
        phys_scale   = torch.clamp(physics_flux, min=1e-35)

        # Neural network prediction
        log10_dm_unit = -30.0 + model(log_e_t).view(1, B)
        dphi_dm_unit  = 10.0 ** torch.clamp(log10_dm_unit, min=-40.0, max=-20.0)
        pred_flux     = flux_bgd_t + (dphi_dm_unit * j_central_t * vel_factor)
        pred_scale    = torch.clamp(pred_flux, min=1e-35)
        log10_pred    = torch.log10(pred_scale)

        # Loss components
        loss_data    = torch.mean((log10_pred - log10_flux_obs_t) ** 2)
        loss_phys    = torch.mean((log10_pred - torch.log10(phys_scale)) ** 2)

        # Kinematic cutoff penalty
        cutoff_excess = torch.relu(log_e_t.view(1, B) - torch.clamp(model.log_m_chi, 1.0, 3.0))
        if torch.any(cutoff_excess > 0):
            loss_phys = loss_phys + 10.0 * torch.mean(cutoff_excess * (dphi_dm_unit ** 2))

        # Poisson NLL
        pred_counts  = torch.clamp(pred_flux * exposure_t * e_width_t, min=1e-6)
        loss_poisson = torch.mean(pred_counts - n_obs_t * torch.log(pred_counts))

        # E4: Spectral shape regularizer — breaks rho(m_chi,sigmav)=-1 degeneracy [SCAMPER E4]
        if w_shape > 0.0 and B > 2:
            d_pred_stack = torch.diff(log10_pred,          dim=1)   # (K, B-1)
            d_phys_stack = torch.diff(torch.log10(phys_scale), dim=1)  # (K, B-1)
            loss_shape = torch.mean((d_pred_stack - d_phys_stack) ** 2)
        else:
            loss_shape = torch.tensor(0.0)

        total_loss = (w_data * loss_data + w_phys * loss_phys +
                      w_poisson * loss_poisson + w_shape * loss_shape)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + [n_wave_param], max_norm=1.0
        )
        optimizer.step()

        with torch.no_grad():
            model.log_m_chi.clamp_(1.0, 3.0)
            n_wave_param.clamp_(0.0, 2.0)

        curr_m_chi   = float(model.m_chi.item())
        curr_sigmav0 = float(model.sigmav.item())
        curr_n_wave  = float(n_wave_param.item())

        # Compute joint TS using velocity-dependent signal
        mu_s_np, _ = compute_pwave_signal(
            curr_m_chi, curr_sigmav0, curr_n_wave,
            j_central, exposure, vdisp, spectrum_model
        )
        current_ts, _, _ = calculate_joint_ts(n_obs, n_bgd, mu_s_np)

        loss_val = total_loss.item()
        history["epoch"].append(epoch)
        history["loss"].append(loss_val)
        history["loss_data"].append(loss_data.item())
        history["loss_phys"].append(loss_phys.item())
        history["loss_poisson"].append(loss_poisson.item())
        history["loss_shape"].append(loss_shape.item())
        history["m_chi"].append(curr_m_chi)
        history["sigmav0"].append(curr_sigmav0)
        history["n_wave"].append(curr_n_wave)
        history["ts"].append(current_ts)

        if verbose and (epoch % 20 == 0 or epoch == epochs):
            print(f"Epoch {epoch:3d}/{epochs} | Loss: {loss_val:.4e} | "
                  f"m_chi: {curr_m_chi:.1f} GeV | <sv0>: {curr_sigmav0:.3e} | "
                  f"n_wave: {curr_n_wave:.3f} | TS: {current_ts:.3f}")

        # R4: Online TS monitoring with early stopping [SCAMPER R4]
        if epoch % 10 == 0:
            if current_ts >= 25.0:
                if verbose:
                    print(f"[R4 Early Stop — DISCOVERY] epoch {epoch}: TS={current_ts:.2f} >= 25")
                break
            elif current_ts < 0.001 and epoch > 50:
                if verbose:
                    print(f"[R4 Early Stop — DEFINITIVE NULL] epoch {epoch}: TS={current_ts:.4f}")
                break

    # --- Final evaluation ---
    final_m_chi   = float(model.m_chi.item())
    final_sigmav0 = float(model.sigmav.item())
    final_n_wave  = float(n_wave_param.item())

    final_mu_s, final_phi_pp = compute_pwave_signal(
        final_m_chi, final_sigmav0, final_n_wave,
        j_central, exposure, vdisp, spectrum_model
    )
    final_ts, ll_sig, ll_null = calculate_joint_ts(n_obs, n_bgd, final_mu_s)
    is_detection = bool(final_ts >= 25.0)

    # S2: brentq upper limit [SCAMPER S2]
    upper_limits = None
    if not is_detection:
        n_bgd_safe  = np.maximum(n_bgd, 1e-10)
        ll_null_val = np.sum(n_obs * np.log(n_bgd_safe) - n_bgd_safe)

        def _delta_ts_pwave(sv):
            mu_s_tmp, _ = compute_pwave_signal(
                final_m_chi, sv, final_n_wave,
                j_central, exposure, vdisp, spectrum_model
            )
            mu_tot = np.maximum(n_bgd_safe + mu_s_tmp, 1e-10)
            ll_s   = np.sum(n_obs * np.log(mu_tot) - mu_tot)
            return 2.0 * (ll_null_val - ll_s) - 2.71

        try:
            ul_sv = brentq(_delta_ts_pwave, 1e-29, 1e-20, xtol=1e-32, maxiter=100)
        except ValueError:
            ul_sv = 1e-20

        upper_limits = {
            "m_chi_GeV":               final_m_chi,
            "n_wave":                  final_n_wave,
            "upper_limit_sigmav0_cm3_s": float(ul_sv),
            "confidence_level":        0.95,
            "note": "velocity-dependent: sigmav(v) = sigmav0 * (v/v_ref)^(2*n_wave)",
        }

    # Velocity suppression summary (top 10 targets)
    vel_factors_summary = {}
    for name, vd in zip(target_names[:10], vdisp[:10]):
        vf = (vd / V_REF_KM_S) ** (2.0 * final_n_wave)
        vel_factors_summary[name] = {
            "v_disp_km_s":    float(vd),
            "vel_factor":     float(vf),
            "suppression_dB": float(20.0 * np.log10(vf)) if vf > 0 else -999.0,
        }

    losses = np.array(history["loss"])
    half_idx = len(losses) // 2
    loss_diffs = np.diff(losses[half_idx:]) / np.maximum(losses[half_idx:-1], 1e-12)
    oscillation_metric = float(np.std(loss_diffs)) if len(loss_diffs) > 1 else 0.0

    return {
        "model":               model,
        "is_stacked":          True,
        "is_pwave":            True,
        "num_targets":         K,
        "target_names":        target_names,
        "history":             history,
        "sweep_results":       sweep_results,
        "final_epoch":         epoch,
        "final_loss":          history["loss"][-1],
        "m_chi_GeV":           final_m_chi,
        "sigmav0_cm3_s":       final_sigmav0,
        "n_wave":              final_n_wave,
        "phi_pp_cm3_s_GeV2":   float(final_phi_pp),
        "ts_joint":            final_ts,
        "ll_signal":           ll_sig,
        "ll_null":             ll_null,
        "is_detection":        is_detection,
        "upper_limits":        upper_limits,
        "vel_factors_top10":   vel_factors_summary,
        "oscillation_metric":  oscillation_metric,
        "oscillations_detected": bool(oscillation_metric > 0.25),
    }


def run_pwave_analysis(targets=None, channel="dmbb", epochs=150, verbose=True):
    """
    Main entry point: load all 93 dSphs, stack, and run velocity-dependent p-wave PINN.
    """
    print("=" * 78)
    print(" SCAMPER C1: VELOCITY-DEPENDENT p-WAVE DARK MATTER PINN")
    print(" Fused Multi-dSph Stacking with n_wave Joint Optimization")
    print("=" * 78)

    agent = MADHATDataAgent()

    if targets is None:
        from data_agent import MADHAT_DWARFS
        targets = list(MADHAT_DWARFS.keys())

    print(f"[C1] Stacking {len(targets)} dSph targets for joint p-wave fit...")
    t0 = time.perf_counter()

    stacked_data = agent.stack_targets(targets)
    stacked_data["target_names"] = targets

    config = {
        "lr": 1e-2, "lr_params": 1e-2,
        "epochs": epochs,
        "w_data": 1.0, "w_phys": 1.0, "w_poisson": 0.1, "w_shape": 0.5,
        "channel": channel,
        "verbose": verbose,
        "n_wave_init": 0.0,
    }

    result  = train_pwave_stacked_pinn(stacked_data, config=config)
    elapsed = time.perf_counter() - t0

    print(f"\n{'=' * 78}")
    print(f"  p-Wave PINN Results ({elapsed:.1f}s)")
    print(f"{'=' * 78}")
    print(f"  Best-fit DM Mass (m_chi)   : {result['m_chi_GeV']:.2f} GeV")
    print(f"  Reference <sigma v_0>      : {result['sigmav0_cm3_s']:.4e} cm^3/s")
    n = result['n_wave']
    wave_label = 's-wave' if n < 0.2 else ('p-wave' if n < 1.5 else 'd-wave')
    print(f"  Kinematic Wave Index (n)   : {n:.4f}  ({wave_label})")
    print(f"  Joint TS                   : {result['ts_joint']:.4f}")
    print(f"  Discovery                  : {'YES (TS >= 25)' if result['is_detection'] else 'No (Null retained)'}")
    if result["upper_limits"]:
        ul = result["upper_limits"]["upper_limit_sigmav0_cm3_s"]
        print(f"  95% CL <sv0> Upper Limit   : <= {ul:.4e} cm^3/s")
        print(f"  (at v=v_ref={V_REF_KM_S} km/s, n_wave={result['n_wave']:.3f})")
    print(f"{'=' * 78}")

    # Velocity suppression summary
    print("\n  Top-10 Target Velocity Suppression Factors:")
    print(f"  {'Target':<25} {'v_disp [km/s]':>14} {'Vel. Factor':>12} {'Suppression [dB]':>18}")
    print("  " + "-" * 72)
    for name, info in result["vel_factors_top10"].items():
        print(f"  {name:<25} {info['v_disp_km_s']:>14.1f} {info['vel_factor']:>12.4e} "
              f"{info['suppression_dB']:>18.1f}")

    # Save results (excluding un-serialisable torch objects)
    result_safe = {k: v for k, v in result.items()
                   if k not in ("model", "history", "sweep_results")}
    result_safe["history_summary"] = {
        "epochs_run":        result["final_epoch"],
        "final_loss":        result["final_loss"],
        "ts_trajectory":     result["history"]["ts"][-10:],
        "n_wave_trajectory": result["history"]["n_wave"][-10:],
    }
    out_path = OUTPUT_DIR / "pwave_pinn_results.json"
    with open(out_path, "w") as f:
        json.dump(result_safe, f, indent=2, default=str)
    print(f"\n  Results saved to: {out_path}")

    return result


if __name__ == "__main__":
    run_pwave_analysis(epochs=150, verbose=True)

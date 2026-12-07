"""
Physics Agent: Dark Matter Physics & Optimization Agent
Manages, executes, monitors, and self-corrects PINN models from 'pinn_model.py'.
Handles Test Statistic (TS) evaluation, 95% CL upper limits, and multi-dwarf cross-validation.
"""

from pathlib import Path
import argparse
import sys
import numpy as np

# Import Data Agent and PINN modules
from data_agent import MADHATDataAgent
import pinn_model
from autonomous_experimenter import (
    AutonomousResearchLoop,
    quantify_parameter_uncertainties,
    quantify_spectral_uncertainties,
    quantify_spatial_uncertainties,
    select_adaptive_targets,
    select_adaptive_hyperparameters,
    DWARF_COORDINATES
)


# Standard benchmark secondary dwarfs for cross-validation
DEFAULT_SECONDARY_DWARFS = ["Segue 1", "Ursa Minor", "Reticulum II", "Coma Berenices", "Willman 1"]


class PhysicsAgent:
    """
    Dark Matter Physics & Optimization Agent:
      - PINN execution & monitoring
      - Self-correction on loss oscillations & adaptive learning rates
      - Test Statistic (TS) evaluation & Wilks' theorem discovery protocol
      - 95% CL profile likelihood upper limit calculation
      - Multi-dwarf cross-validation
      - Vectorized multi-dSph joint stacking
      - Autonomous Experimental Design & Adaptive Decision-Making:
          1. Uncertainty Quantification (parameter CI, spectral residuals, spatial pulls)
          2. Adaptive Target & Parameter Selection (EIG acquisition, sky coordinates)
          3. Execution & Feedback Loop (autonomous sequencing & iterative refinement)
    """
    def __init__(self, data_agent=None):
        self.data_agent = data_agent if data_agent is not None else MADHATDataAgent()
        self.history_records = []

    def execute_pinn(self, target="Draco", data_path=None, channel="dmbb", lr=1e-2, lr_params=1e-2, w_phys=1.0, w_data=1.0, 
                     w_poisson=0.1, epochs=500, verbose=False):
        """
        Responsibility 1: Import and run training routines from 'pinn_model.py'.
        """
        # Fetch or load clean dSph target data from Data Agent
        if data_path is not None:
            target_data = self.data_agent.load_target_data(data_path)
        else:
            target_data = self.data_agent.fetch_target_data(target, binning="8bpd", save_files=True)
        
        config = {
            "lr": float(lr),
            "lr_params": float(lr_params),
            "epochs": int(epochs),
            "w_data": float(w_data),
            "w_phys": float(w_phys),
            "w_poisson": float(w_poisson),
            "channel": channel,
            "verbose": verbose
        }
        
        # Execute PINN training
        result = pinn_model.train_pinn(target_data, config=config)
        result["target_name"] = target_data["target_name"]
        result["target_id"] = target_data["target_id"]
        result["channel"] = channel
        result["config"] = config
        result["data_dict"] = target_data
        return result

    def monitor(self, result):
        """
        Responsibility 2: Monitor and summarize Loss convergence, TS, m_chi, and <sigma v>.
        """
        history = result.get("history", {})
        is_stacked = result.get("is_stacked", False)
        target_label = (
            f"Joint Stacking ({result.get('num_targets', len(result.get('target_names', [])))} dSphs)"
            if is_stacked
            else result.get("target_name", "Unknown")
        )
        metrics = {
            "target":               target_label,
            "is_stacked":           is_stacked,
            "num_targets":          result.get("num_targets", 1),
            "channel":              result.get("channel", "dmbb"),
            "epochs":               result.get("final_epoch", 0),
            "final_loss":           result.get("final_loss", 0.0),
            "loss_data":            history.get("loss_data",    [-1])[-1],
            "loss_phys":            history.get("loss_phys",    [-1])[-1],
            "loss_poisson":         history.get("loss_poisson", [-1])[-1],
            "m_chi_GeV":            result.get("m_chi_GeV", 0.0),
            "sigmav_cm3_s":         result.get("sigmav_cm3_s", 0.0),
            "Phi_PP_cm3_s_GeV2":    result.get("phi_pp_cm3_s_GeV2", 0.0),
            "TS":                   result.get("test_statistic_ts", 0.0),
            "TS_joint":             result.get("ts_joint", result.get("test_statistic_ts", 0.0)),
            "TS_null":              result.get("ts_null", 0.0),
            "is_detection":         result.get("is_detection", False),
            "oscillation_metric":   result.get("oscillation_metric", 0.0),
            "oscillations_detected": result.get("oscillations_detected", False)
        }
        return metrics

    def run_stacked_pipeline(self, stacked_data=None, top_n=30, full_93=False, channel="dmbb", lr=1e-2, 
                             epochs=100, verbose=False):
        """
        Executes fast vectorized joint PINN optimization across stacked dSph targets.
        - Optimizes global m_chi and combined <sigma v>.
        - Computes global joint Test Statistic (TS_joint).
        - IF TS_joint >= 25: Reports candidate discovery parameters (m_chi, <sv>).
        - IF TS_joint < 25: Reports 95% CL joint upper limit bounds (<sv>_UL).
        """
        if stacked_data is None:
            stacked_data = self.data_agent.get_joint_stacked_data(
                top_n=top_n, full_93=full_93, binning="8bpd", save_files=True
            )

        config = {
            "lr": float(lr),
            "lr_params": float(lr),
            "epochs": int(epochs),
            "channel": channel,
            "verbose": verbose
        }

        result = pinn_model.train_pinn(stacked_data, config=config)
        result["channel"] = channel
        result["config"] = config
        result["data_dict"] = stacked_data
        result["target_name"] = f"Joint Stacking ({result.get('num_targets', 30)} dSphs)"
        result["target_id"] = 0

        self.history_records.append(result)
        return result

    def run_with_self_correction(self, target="Draco", data_path=None, channel="dmbb", initial_lr=1e-2, 
                                initial_w_phys=1.0, epochs=500, max_retries=3, verbose=False):
        """
        Responsibility 3: Self-Correction
        - Modifies learning rates or physics loss weights if training oscillates.
        - Triggers upper limits calculation if TS < 25.
        - Triggers cross-validation if TS >= 25.
        """
        curr_lr = initial_lr
        curr_w_phys = initial_w_phys
        attempt = 0
        final_result = None

        while attempt <= max_retries:
            attempt += 1
            if verbose or attempt > 1:
                target_label = data_path if data_path is not None else target
                print(f"[PhysicsAgent] Running attempt {attempt}/{max_retries + 1} for {target_label} (lr={curr_lr:.2e}, w_phys={curr_w_phys:.2f})...")

            result = self.execute_pinn(
                target=target,
                data_path=data_path,
                channel=channel,
                lr=curr_lr,
                w_phys=curr_w_phys,
                epochs=epochs,
                verbose=verbose
            )

            metrics = self.monitor(result)

            # Check if training oscillated
            if metrics["oscillations_detected"] and attempt <= max_retries:
                # Self-Correction: Reduce learning rate and adjust physics loss weight
                new_lr = curr_lr * 0.5
                new_w_phys = curr_w_phys * 1.5
                print(f"[PhysicsAgent Self-Correction] Oscillation detected (metric={metrics['oscillation_metric']:.3f} > 0.25). "
                      f"Modifying hyperparameters: lr {curr_lr:.2e} -> {new_lr:.2e}, w_phys {curr_w_phys:.2f} -> {new_w_phys:.2f}")
                curr_lr = new_lr
                curr_w_phys = new_w_phys
                continue

            final_result = result
            break

        # Decision based on Test Statistic (TS)
        ts_val = final_result["test_statistic_ts"]
        cross_val_results = None

        if ts_val < 25.0:
            # Trigger upper limits calculation
            if final_result["upper_limits"] is None:
                # Ensure upper limits are populated
                if data_path is not None:
                    target_data = self.data_agent.load_target_data(data_path)
                else:
                    target_data = self.data_agent.fetch_target_data(target, binning="8bpd", save_files=False)
                spec = pinn_model.load_spectrum_model(channel)
                final_result["upper_limits"] = pinn_model.calculate_upper_limit(
                    target_data["n_obs"],
                    target_data["n_bgd_mean"],
                    target_data["exposure_cm2_s"],
                    target_data["j_factor"]["J_central_GeV2_cm5"],
                    final_result["m_chi_GeV"],
                    spec,
                    cl=0.95
                )
        else:
            # Responsibility 4: Cross-Validation on secondary dwarf galaxy datasets
            print(f"[PhysicsAgent] Potential signal detected (TS = {ts_val:.2f} >= 25)! Initiating cross-validation...")
            cross_val_results = self.cross_validate_signal(
                candidate_m_chi=final_result["m_chi_GeV"],
                candidate_sigmav=final_result["sigmav_cm3_s"],
                channel=channel,
                primary_target=target
            )
            final_result["cross_validation"] = cross_val_results

        self.history_records.append(final_result)
        return final_result

    def cross_validate_signal(self, candidate_m_chi, candidate_sigmav, channel="dmbb", 
                              primary_target="Draco", secondary_targets=None):
        """
        Responsibility 4: Cross-Validation
        Tests signals (TS >= 25) on secondary dwarf galaxy datasets to prevent false positives.
        """
        if secondary_targets is None:
            secondary_targets = [d for d in DEFAULT_SECONDARY_DWARFS if d.lower() != primary_target.lower()]

        spec = pinn_model.load_spectrum_model(channel)
        validation_report = {
            "candidate_m_chi_GeV": candidate_m_chi,
            "candidate_sigmav_cm3_s": candidate_sigmav,
            "primary_target": primary_target,
            "targets_evaluated": {},
            "consistent_detections": 0,
            "contradictions": 0,
            "verdict": ""
        }

        for sec_target in secondary_targets:
            try:
                tdata = self.data_agent.fetch_target_data(sec_target, binning="8bpd", save_files=False)
                j_val = float(tdata["j_factor"]["J_central_GeV2_cm5"])
                exp_val = float(tdata["exposure_cm2_s"])
                n_obs = np.array(tdata["n_obs"])
                n_bgd = np.array(tdata["n_bgd_mean"])
                
                # Theoretical predicted signal counts in secondary dwarf
                phi_dm_bins, _, _ = pinn_model.get_theoretical_dm_flux(
                    candidate_m_chi, candidate_sigmav, j_val, spec
                )
                mu_s_sec = phi_dm_bins * exp_val
                ts_sec = pinn_model.calculate_ts(n_obs, n_bgd, mu_s_sec)

                # Check if observed counts violate predicted signal (e.g. signal exceeds observed by >3sigma)
                expected_total = n_bgd + mu_s_sec
                # Discrepancy metric
                excess_violation = np.sum(np.maximum(0, mu_s_sec - (n_obs - n_bgd))) / np.maximum(1.0, np.sum(np.sqrt(n_bgd)))

                target_res = {
                    "target_name": tdata["target_name"],
                    "log10_J": tdata["j_factor"]["log10_J"],
                    "TS": ts_sec,
                    "expected_signal_counts": float(np.sum(mu_s_sec)),
                    "observed_counts": int(np.sum(n_obs)),
                    "mean_bgd_counts": float(np.sum(n_bgd)),
                    "is_compatible": bool(excess_violation < 5.0)
                }
                validation_report["targets_evaluated"][tdata["target_name"]] = target_res
                
                if target_res["is_compatible"]:
                    validation_report["consistent_detections"] += 1
                else:
                    validation_report["contradictions"] += 1

            except Exception as e:
                validation_report["targets_evaluated"][sec_target] = {"error": str(e)}

        if validation_report["contradictions"] > 0:
            validation_report["verdict"] = "FALSE_POSITIVE_SUSPECTED (Ruled out by secondary dwarf limits)"
        else:
            validation_report["verdict"] = "SIGNAL_CONSISTENT (Supported across secondary dwarf datasets)"

        return validation_report

    def print_summary(self, result):
        """
        Prints a clean, scientific-grade DM analysis report.
        Sections: Convergence | DM Parameters | Discovery Protocol | Verdict
        """
        m = self.monitor(result)
        ul = result.get("upper_limits")
        cv = result.get("cross_validation")

        if m.get("is_stacked", False):
            W = 74
            print("\n" + "=" * W)
            print(f" MULTI-DSPH JOINT PINN SEARCH  |  {m['target'].upper()}  |  channel: {m['channel']}")
            print("=" * W)
            print(f" [1] VECTORIZED JOINT CONVERGENCE")
            print(f"     Targets Stacked: {m['num_targets']} dSph targets")
            print(f"     Epochs         : {m['epochs']}")
            print(f"     Final Loss     : {m['final_loss']:.4e}  (data: {m['loss_data']:.2e} | phys: {m['loss_phys']:.2e})")
            print("-" * W)
            print(f" [2] GLOBAL DARK MATTER PARAMETERS  [search range: 10–1000 GeV]")
            print(f"     Global m_chi   = {m['m_chi_GeV']:.2f} GeV")
            print(f"     Combined <sv>  = {m['sigmav_cm3_s']:.4e} cm^3 s^-1")
            print(f"     Phi_PP         = {m['Phi_PP_cm3_s_GeV2']:.4e} cm^3 s^-1 GeV^-2")
            print("-" * W)
            print(f" [3] DISCOVERY PROTOCOL & JOINT TEST STATISTIC")
            print(f"     TS_joint       = {m['TS_joint']:.4f}  (Null sanity check: {m['TS_null']:.4f})")
            threshold_tag = ">= 25 (~5-sigma, CANDIDATE DISCOVERY)" if m["is_detection"] else "< 25 (Null hypothesis retained)"
            print(f"     Threshold      : {threshold_tag}")
            print("-" * W)
            print(f" [4] SCIENTIFIC VERDICT & BOUNDS")
            if m["is_detection"]:
                print(f"     *** CANDIDATE DISCOVERY REPORTED (TS_joint = {m['TS_joint']:.2f} >= 25) ***")
                print(f"     Parameters: m_chi = {m['m_chi_GeV']:.2f} GeV, <sigma v> = {m['sigmav_cm3_s']:.4e} cm^3 s^-1")
            else:
                print(f"     No significant excess in joint likelihood (TS_joint = {m['TS_joint']:.4f} < 25).")
                if ul:
                    print(f"     95% CL Joint Upper Limits (m_chi = {ul['m_chi_GeV']:.2f} GeV):")
                    print(f"       <sigma v>_UL  <= {ul['upper_limit_sigmav_cm3_s']:.4e} cm^3 s^-1")
                    print(f"       Phi_PP_UL     <= {ul['upper_limit_Phi_PP_cm3_s_GeV2']:.4e} cm^3 s^-1 GeV^-2")
            print("=" * W + "\n")
            return

        W = 70
        print("\n" + "=" * W)
        print(f" DM SIGNAL SEARCH  |  {m['target'].upper()}  |  channel: {m['channel']}")
        print("=" * W)

        # --- [1] Convergence ---
        conv_tag = "OSCILLATIONS RESOLVED" if m["oscillations_detected"] else "CONVERGED"
        print(f" [1] CONVERGENCE")
        print(f"     Status  : {conv_tag}  (osc. metric: {m['oscillation_metric']:.3f})")
        print(f"     Epochs  : {m['epochs']}")
        print(f"     Loss    : {m['final_loss']:.4e}  "
              f"(log-data: {m['loss_data']:.2e} | phys: {m['loss_phys']:.2e} | poisson: {m['loss_poisson']:.2e})")
        print("-" * W)

        # --- [2] Estimated DM Parameters ---
        print(f" [2] ESTIMATED DARK MATTER PARAMETERS  [search range: m_chi in 10–1000 GeV]")
        print(f"     m_chi       = {m['m_chi_GeV']:.2f} GeV")
        print(f"     <sigma v>   = {m['sigmav_cm3_s']:.4e} cm^3 s^-1")
        print(f"     Phi_PP      = {m['Phi_PP_cm3_s_GeV2']:.4e} cm^3 s^-1 GeV^-2")
        print("-" * W)

        # --- [3] Discovery Protocol ---
        print(f" [3] DISCOVERY PROTOCOL  |  TS = 2*(LL_signal - LL_null)")
        print(f"     TS (signal) = {m['TS']:.4f}")
        print(f"     TS (null)   = {m['TS_null']:.4f}  [sanity: expect ~0]")
        threshold_tag = ">= 25 (~5σ, POTENTIAL SIGNAL)" if m["is_detection"] else "< 25  (null hypothesis retained)"
        print(f"     Threshold   : {threshold_tag}")
        print("-" * W)

        # --- [4] Outcome ---
        print(f" [4] OUTCOME")
        if m["is_detection"]:
            print(f"     *** POTENTIAL SIGNAL DETECTED (TS = {m['TS']:.2f} >= 25) ***")
            print(f"     Secondary-galaxy validation REQUIRED to exclude false positives.")
            if cv:
                verdict = cv.get("verdict", "UNKNOWN")
                n_compat = cv.get("consistent_detections", 0)
                n_total  = len(cv.get("targets_evaluated", {}))
                print(f"     Cross-validation: {n_compat}/{n_total} secondary dwarfs compatible")
                print(f"     Verdict : {verdict}")
                for d_name, d_res in cv.get("targets_evaluated", {}).items():
                    if "error" not in d_res:
                        compat_flag = "OK" if d_res["is_compatible"] else "REJECT"
                        print(
                            f"       {d_name:16s}  TS={d_res['TS']:5.2f}  "
                            f"Exp.signal={d_res['expected_signal_counts']:6.2f}  "
                            f"Obs={d_res['observed_counts']:3d}  [{compat_flag}]"
                        )
        else:
            print(f"     No significant excess (TS = {m['TS']:.4f} < 25).")
            if ul:
                print(f"     95% CL upper limits  (m_chi = {ul['m_chi_GeV']:.2f} GeV):")
                print(f"       <sigma v>_UL  <= {ul['upper_limit_sigmav_cm3_s']:.4e} cm^3 s^-1")
                print(f"       Phi_PP_UL     <= {ul['upper_limit_Phi_PP_cm3_s_GeV2']:.4e} cm^3 s^-1 GeV^-2")
        print("=" * W + "\n")

    # ==========================================================================
    # CORE CAPABILITY: AUTONOMOUS EXPERIMENTAL DESIGN & ADAPTIVE DECISION-MAKING
    # ==========================================================================
    def evaluate_uncertainties(self, pinn_result=None, stacked_data=None, channel="dmbb"):
        """
        Responsibility 5: Uncertainty Quantification (UQ)
        - Profile likelihood parameter confidence intervals (68% 1-sigma, 95% CL)
        - Fisher Information Matrix & parameter error covariance
        - J-factor systematic error propagation
        - Spectral bin-by-bin Poisson residuals and flux variance
        - Spatial target-by-target residual pulls across 93 dSphs & sky coordinates
        """
        if stacked_data is None:
            stacked_data = self.data_agent.get_joint_stacked_data(full_93=True, binning="8bpd", save_files=False)
        if pinn_result is None:
            pinn_result = self.history_records[-1] if self.history_records else self.run_stacked_pipeline(stacked_data=stacked_data)

        param_uq = quantify_parameter_uncertainties(stacked_data, pinn_result, channel=channel)
        spectral_uq = quantify_spectral_uncertainties(stacked_data, pinn_result, channel=channel)
        spatial_uq = quantify_spatial_uncertainties(stacked_data, pinn_result)

        return {
            "parameter_uq": param_uq,
            "spectral_uq": spectral_uq,
            "spatial_uq": spatial_uq,
            "stacked_data": stacked_data,
            "pinn_result": pinn_result
        }

    def select_adaptive_targets(self, spatial_uq, spectral_uq, top_k=5):
        """
        Responsibility 6: Adaptive Target & Parameter Selection
        Computes Fisher Information Gain (EIG) acquisition function across all sky coordinates.
        Dynamically identifies optimal sky coordinates and targeted hyperparameter configurations.
        """
        return select_adaptive_targets(spatial_uq, spectral_uq, top_k=top_k)

    def run_autonomous_loop(self, max_iterations=2, verbose=True):
        """
        Responsibility 7: Autonomous Execution & Feedback Loop
        Proposes and autonomously sequences subsequent computational runs, simulations,
        or data queries to refine the model's accuracy iteratively.
        Maintains strict physics constraints while optimizing discovery with minimal overhead.
        """
        loop = AutonomousResearchLoop(data_agent=self.data_agent, physics_agent=self)
        result = loop.run_cycle(max_iterations=max_iterations, verbose=verbose)
        self.history_records.append(result["final_pinn"])
        return result

    def run_scientific_verification(self, pinn_result=None, stacked_data=None):
        """
        Responsibility 8: Scientific Verification & Physics Sanity Protocol
        Executes strict 4-pillar scientific audit across Fermi-LAT data and PINN outputs:
          1. Physical bound checks (m_chi in [10, 1000] GeV, kinematic cutoff, flux non-negativity)
          2. J-factor & flux consistency across 93 dSphs
          3. 95% CL exclusion limits benchmark cross-reference (<= 1.6536e-27 cm^3/s at 300 GeV)
          4. Bias minimization & autonomous ReAct self-correction
        """
        from verification_protocol import ScientificVerificationProtocol
        verifier = ScientificVerificationProtocol(data_agent=self.data_agent)
        return verifier.execute_full_verification(pinn_result=pinn_result, stacked_data=stacked_data)


def main():
    parser = argparse.ArgumentParser(description="Physics Agent: Dark Matter PINN Optimization, Inference & Autonomous Decision-Making")
    parser.add_argument("--target", type=str, default="Draco", help="Target dwarf name or ID (default: Draco)")
    parser.add_argument("--channel", type=str, default="dmbb", help="Annihilation channel (default: dmbb)")
    parser.add_argument("--lr", type=float, default=1e-2, help="Learning rate (default: 0.01)")
    parser.add_argument("--w_phys", type=float, default=1.0, help="Physics loss weight (default: 1.0)")
    parser.add_argument("--epochs", type=int, default=500, help="Training epochs (default: 500)")
    parser.add_argument("--autonomous", action="store_true", help="Launch autonomous experimental design and adaptive decision loop")
    parser.add_argument("--verify", action="store_true", help="Run full Scientific Verification & Physics Sanity Protocol")
    parser.add_argument("--iterations", type=int, default=2, help="Max iterations for autonomous research loop (default: 2)")
    parser.add_argument("--verbose", action="store_true", help="Print epoch training progress")
    args = parser.parse_args()

    agent = PhysicsAgent()

    if args.verify:
        agent.run_scientific_verification()
    elif args.autonomous:
        agent.run_autonomous_loop(max_iterations=args.iterations, verbose=args.verbose)
    else:
        res = agent.run_with_self_correction(
            target=args.target,
            channel=args.channel,
            initial_lr=args.lr,
            initial_w_phys=args.w_phys,
            epochs=args.epochs,
            verbose=args.verbose
        )
        agent.print_summary(res)


if __name__ == "__main__":
    main()

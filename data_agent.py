"""
MADHATv2 Data Agent for Dark Matter & Gamma-ray Analysis Pipeline
Retrieves, cleans, and formats dSph target data (energy bins, flux, J-factors, PMF)
into clean NumPy arrays and CSV files for the Physics Agent.
"""

from pathlib import Path
import csv
import json
import numpy as np

# 93 Dwarf Spheroidal Galaxies and candidates catalog in MADHATv2
MADHAT_DWARFS = [
    "Aquarius II", "Bootes I", "Bootes II", "Bootes III", "Canes Venatici I", "Canes Venatici II",
    "Canis Major", "Carina", "Carina II", "Carina III", "Cetus II", "Cetus III", "Columba I",
    "Coma Berenices", "Crater II", "Draco", "Draco II", "Eridanus II", "Eridanus III", "Fornax",
    "Grus I", "Grus II", "Hercules", "Horologium I", "Horologium II", "Hydra II", "Hydrus I",
    "Indus II", "Kim 2", "Laevens 3", "Leo I", "Leo II", "Leo IV", "Leo T", "Leo V", "Pegasus III",
    "Phoenix II", "Pictor I", "Pictor II", "Pisces II", "Reticulum II", "Reticulum III", "Sagittarius",
    "Sagittarius II", "Sculptor", "Segue 1", "Segue 2", "Sextans", "Triangulum II", "Tucana II",
    "Tucana III", "Tucana IV", "Tucana V", "Ursa Major I", "Ursa Major II", "Ursa Minor", "Virgo I",
    "Willman 1", "Antlia II", "Balbinot 1", "Bliss 1", "Bootes IV", "Bootes V", "Centaurus I",
    "DELVE 1", "DELVE 2", "DELVE 3", "DELVE 4", "DELVE 5", "DES 1", "DES 3", "DES 4", "DES 5",
    "DES Sgr 1", "DES Sgr 2", "Eridanus IV", "Gaia 3", "HSC 1", "Kim 1", "Kim 3", "Koposov 1",
    "Koposov 2", "Laevens 1", "Leo Minor I", "Munoz 1", "Pegasus IV", "PS1 1", "Segue 3", "Smash 1",
    "Torrealba 1", "Virgo II", "YMCA 1", "Ursa Major III"
]

# Standard 16 logarithmic energy bin edges in GeV (8 bins per decade from 1 to 100 GeV)
ENERGY_BIN_EDGES_8BPD = 10.0 ** np.linspace(0.0, 2.0, 17)
ENERGY_BIN_LOW_8BPD = ENERGY_BIN_EDGES_8BPD[:-1]
ENERGY_BIN_HIGH_8BPD = ENERGY_BIN_EDGES_8BPD[1:]
ENERGY_BIN_CENTER_8BPD = np.sqrt(ENERGY_BIN_LOW_8BPD * ENERGY_BIN_HIGH_8BPD)
ENERGY_BIN_WIDTH_8BPD = ENERGY_BIN_HIGH_8BPD - ENERGY_BIN_LOW_8BPD


class MADHATDataAgent:
    def __init__(self, base_dir=None):
        if base_dir is None:
            # Default to MADHATv2 package directory
            base_path = Path(__file__).resolve().parent
            raw_dir = base_path / "MADHATv2_raw" / "MADHATv2-main"
            if raw_dir.exists():
                self.base_dir = raw_dir
            else:
                self.base_dir = base_path
        else:
            self.base_dir = Path(base_dir)

        self.input_dir = self.base_dir / "Input"
        self.pmf_dir = self.base_dir / "PMFdata"
        self.output_dir = Path(__file__).resolve().parent / "data"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._name_to_id = {name.lower(): idx + 1 for idx, name in enumerate(MADHAT_DWARFS)}
        self._id_to_name = {idx + 1: name for idx, name in enumerate(MADHAT_DWARFS)}
        self._nobs_cache = {}
        self._pmf_cache = {}

    def resolve_target(self, target):
        """Resolves target name or ID to (dwarf_id, canonical_name)."""
        if isinstance(target, int):
            dwarf_id = target
            if dwarf_id not in self._id_to_name:
                raise ValueError(f"Dwarf ID {dwarf_id} not in range 1-93.")
            return dwarf_id, self._id_to_name[dwarf_id]
        
        target_str = str(target).strip()
        if target_str.isdigit():
            dwarf_id = int(target_str)
            if dwarf_id not in self._id_to_name:
                raise ValueError(f"Dwarf ID {dwarf_id} not in range 1-93.")
            return dwarf_id, self._id_to_name[dwarf_id]
        
        clean_name = target_str.lower()
        if clean_name in self._name_to_id:
            dwarf_id = self._name_to_id[clean_name]
            return dwarf_id, self._id_to_name[dwarf_id]
        
        # Partial match
        matches = [name for name in MADHAT_DWARFS if clean_name in name.lower()]
        if len(matches) == 1:
            dwarf_id = self._name_to_id[matches[0].lower()]
            return dwarf_id, matches[0]
        elif len(matches) > 1:
            raise ValueError(f"Ambiguous target name '{target}'. Matches: {matches}")
        
        raise ValueError(f"Target '{target}' not found in MADHATv2 catalog.")

    def get_j_factor(self, dwarf_id, set_file="set0wumiii.dat", allow_candidate_estimate=True):
        """
        Retrieves J-factor and uncertainties for given dwarf ID from target set file.
        If dwarf has no measured spectroscopic J-factor (candidate ultrafaint),
        provides baseline photometric distance estimate (log10(J)=17.5 +/- 0.6) if allowed.
        """
        set_path = self.input_dir / set_file
        if not set_path.exists():
            for fallback_set in ["set0wumiii.dat", "set0wcariii.dat", "set0.dat", "set1.dat"]:
                if (self.input_dir / fallback_set).exists():
                    set_path = self.input_dir / fallback_set
                    break

        row = np.array([])
        if set_path.exists():
            set_data = np.loadtxt(set_path, comments="#", dtype=float)
            if set_data.ndim == 1:
                set_data = set_data.reshape(1, -1)
            matched = set_data[set_data[:, 0].astype(int) == dwarf_id]
            if len(matched) > 0:
                row = matched

        if len(row) == 0:
            # Check other set files
            for extra_set in sorted(self.input_dir.glob("set*.dat")):
                try:
                    extra_data = np.loadtxt(extra_set, comments="#", dtype=float)
                    if extra_data.ndim == 1:
                        extra_data = extra_data.reshape(1, -1)
                    extra_row = extra_data[extra_data[:, 0].astype(int) == dwarf_id]
                    if len(extra_row) > 0:
                        row = extra_row
                        set_file = extra_set.name
                        break
                except Exception:
                    continue

        if len(row) > 0:
            log10_J = float(row[0, 1])
            dJ_plus = float(row[0, 2])
            dJ_minus = float(row[0, 3])
            is_measured = True
        elif allow_candidate_estimate:
            # Candidate dwarf without spectroscopic velocity dispersion:
            # Standard literature median baseline for ultra-faint dSph candidates
            log10_J = 17.50
            dJ_plus = 0.60
            dJ_minus = 0.60
            set_file = "candidate_photometric_baseline"
            is_measured = False
        else:
            raise ValueError(f"Dwarf ID {dwarf_id} not found in any set file.")

        J_central = 10.0 ** log10_J
        J_upper = 10.0 ** (log10_J + dJ_plus)
        J_lower = 10.0 ** (log10_J - dJ_minus)

        return {
            "source_set": str(set_file),
            "log10_J": log10_J,
            "dJ_plus": dJ_plus,
            "dJ_minus": dJ_minus,
            "J_central_GeV2_cm5": J_central,
            "J_upper_GeV2_cm5": J_upper,
            "J_lower_GeV2_cm5": J_lower,
            "is_measured": is_measured
        }

    def fetch_target_data(self, target, binning="8bpd", set_file="set0wumiii.dat", save_files=True):
        """
        Fetches and formats target data: energy bins, observed counts, exposure, flux, J-factor, PMF.
        Fast in-memory caching avoids repeated disk reads.
        """
        dwarf_id, dwarf_name = self.resolve_target(target)
        j_data = self.get_j_factor(dwarf_id, set_file=set_file)

        if binning == "8bpd":
            n_bins = 16
            e_low = ENERGY_BIN_LOW_8BPD
            e_high = ENERGY_BIN_HIGH_8BPD
            e_center = ENERGY_BIN_CENTER_8BPD
            e_width = ENERGY_BIN_WIDTH_8BPD
            nobs_file = self.pmf_dir / "nobs8bpd.dat"
            pmf_file = self.pmf_dir / "pmf8bpd.dat"
        elif binning == "1b":
            n_bins = 1
            e_low = np.array([1.0])
            e_high = np.array([100.0])
            e_center = np.array([10.0])
            e_width = np.array([99.0])
            nobs_file = self.pmf_dir / "nobs1b.dat"
            pmf_file = self.pmf_dir / "pmf1b.dat"
        else:
            raise ValueError(f"Invalid binning '{binning}'. Choose '8bpd' or '1b'.")

        # Fast cached NOBS load
        if binning not in self._nobs_cache:
            self._nobs_cache[binning] = np.loadtxt(nobs_file, comments="#", dtype=float)
        nobs_raw = self._nobs_cache[binning]

        # Filter for this dwarf ID
        dwarf_mask = (nobs_raw[:, 0].astype(int) == dwarf_id)
        dwarf_nobs = nobs_raw[dwarf_mask]
        if len(dwarf_nobs) != n_bins:
            raise ValueError(f"Expected {n_bins} rows for dwarf {dwarf_id}, found {len(dwarf_nobs)} in {nobs_file}.")

        n_obs = dwarf_nobs[:, 2].astype(int)
        exposure = dwarf_nobs[:, 3]
        exposure_val = float(exposure[0])

        # Fast cached PMF load
        if binning not in self._pmf_cache:
            self._pmf_cache[binning] = np.loadtxt(pmf_file, comments="#", dtype=float)
        pmf_raw = self._pmf_cache[binning]

        n_photons = pmf_raw[:, 0].astype(int)
        d_idx = dwarf_id - 1
        col_start = 1 + d_idx * n_bins
        col_end = col_start + n_bins
        pmf_prob_matrix = pmf_raw[:, col_start:col_end]

        # Calculate Mean Background Counts <N_B> per bin
        n_bgd_mean = np.sum(n_photons[:, None] * pmf_prob_matrix, axis=0)

        # Photon flux calculations
        flux_diff_obs = n_obs / (exposure * e_width)
        flux_int_obs = n_obs / exposure
        flux_diff_bgd = n_bgd_mean / (exposure * e_width)
        flux_int_bgd = n_bgd_mean / exposure
        # Integrated observed flux: Phi = N_obs / Exposure [cm^-2 s^-1]
        flux_int_obs = n_obs / exposure

        # Differential expected background flux: dPhi_bgd/dE = <N_B> / (Exposure * DeltaE)
        flux_diff_bgd = n_bgd_mean / (exposure * e_width)
        flux_int_bgd = n_bgd_mean / exposure

        result = {
            "target_name": dwarf_name,
            "target_id": dwarf_id,
            "binning_scheme": binning,
            "n_bins": n_bins,
            "energy_low_GeV": e_low,
            "energy_high_GeV": e_high,
            "energy_center_GeV": e_center,
            "energy_width_GeV": e_width,
            "exposure_cm2_s": exposure_val,
            "n_obs": n_obs,
            "n_bgd_mean": n_bgd_mean,
            "flux_diff_obs_cm2_s_GeV": flux_diff_obs,
            "flux_int_obs_cm2_s": flux_int_obs,
            "flux_diff_bgd_cm2_s_GeV": flux_diff_bgd,
            "flux_int_bgd_cm2_s": flux_int_bgd,
            "pmf_n_photons": n_photons,
            "pmf_probabilities": pmf_prob_matrix,
            "j_factor": j_data,
            "file_paths": {}
        }

        if save_files:
            safe_name = dwarf_name.lower().replace(" ", "_")
            csv_path = self.output_dir / f"{safe_name}_{binning}.csv"
            npz_path = self.output_dir / f"{safe_name}_{binning}.npz"
            json_meta_path = self.output_dir / f"{safe_name}_metadata.json"

            # Write CSV
            with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "# Target:", dwarf_name,
                    "ID:", dwarf_id,
                    "log10(J):", j_data["log10_J"],
                    "+dJ:", j_data["dJ_plus"],
                    "-dJ:", j_data["dJ_minus"],
                    "Exposure(cm^2 s):", exposure_val
                ])
                writer.writerow([
                    "bin_index",
                    "e_low_GeV",
                    "e_high_GeV",
                    "e_center_GeV",
                    "e_width_GeV",
                    "n_obs",
                    "n_bgd_mean",
                    "flux_diff_obs_cm2_s_GeV",
                    "flux_int_obs_cm2_s",
                    "flux_diff_bgd_cm2_s_GeV",
                    "flux_int_bgd_cm2_s"
                ])
                for b in range(n_bins):
                    writer.writerow([
                        b + 1,
                        f"{e_low[b]:.6e}",
                        f"{e_high[b]:.6e}",
                        f"{e_center[b]:.6e}",
                        f"{e_width[b]:.6e}",
                        n_obs[b],
                        f"{n_bgd_mean[b]:.6e}",
                        f"{flux_diff_obs[b]:.6e}",
                        f"{flux_int_obs[b]:.6e}",
                        f"{flux_diff_bgd[b]:.6e}",
                        f"{flux_int_bgd[b]:.6e}"
                    ])

            # Write NPZ
            np.savez_compressed(
                npz_path,
                target_name=dwarf_name,
                target_id=dwarf_id,
                e_low=e_low,
                e_high=e_high,
                e_center=e_center,
                e_width=e_width,
                exposure=exposure_val,
                n_obs=n_obs,
                n_bgd_mean=n_bgd_mean,
                flux_diff_obs=flux_diff_obs,
                flux_int_obs=flux_int_obs,
                flux_diff_bgd=flux_diff_bgd,
                flux_int_bgd=flux_int_bgd,
                pmf_n_photons=n_photons,
                pmf_probabilities=pmf_prob_matrix,
                log10_j=j_data["log10_J"],
                j_central=j_data["J_central_GeV2_cm5"],
                j_upper=j_data["J_upper_GeV2_cm5"],
                j_lower=j_data["J_lower_GeV2_cm5"],
                dj_plus=j_data["dJ_plus"],
                dj_minus=j_data["dJ_minus"]
            )

            # Write JSON metadata
            meta = {
                "target_name": dwarf_name,
                "target_id": dwarf_id,
                "exposure_cm2_s": exposure_val,
                "j_factor": j_data,
                "csv_path": str(csv_path.resolve()),
                "npz_path": str(npz_path.resolve())
            }
            with open(json_meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

            result["file_paths"] = {
                "csv": str(csv_path.resolve()),
                "npz": str(npz_path.resolve()),
                "json_meta": str(json_meta_path.resolve())
            }

        return result

    def load_target_data(self, data_path):
        """
        Loads preprocessed target data from .npz or .json metadata file into a structured dictionary.
        
        Parameters:
            data_path (str or Path): Path to .npz or .json metadata file.
            
        Returns:
            dict: Structured arrays and metadata identical to fetch_target_data output.
        """
        data_path = Path(data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        json_meta_path = None
        if data_path.suffix == ".json":
            json_meta_path = data_path
            with open(data_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            data_path = Path(meta.get("npz_path", data_path.with_suffix(".npz")))

        if not data_path.exists():
            raise FileNotFoundError(f"Underlying NPZ data file not found: {data_path}")

        npz = np.load(data_path, allow_pickle=True)
        target_name = str(npz["target_name"])
        target_id = int(npz["target_id"])

        j_data = {
            "source_set": "loaded_npz",
            "log10_J": float(npz["log10_j"]),
            "dJ_plus": float(npz["dj_plus"]),
            "dJ_minus": float(npz["dj_minus"]),
            "J_central_GeV2_cm5": float(npz["j_central"]),
            "J_upper_GeV2_cm5": float(npz["j_upper"]),
            "J_lower_GeV2_cm5": float(npz["j_lower"])
        }

        if json_meta_path is None:
            expected_json = data_path.parent / f"{target_name.lower().replace(' ', '_')}_metadata.json"
            if expected_json.exists():
                json_meta_path = expected_json
            else:
                json_meta_path = data_path.with_suffix(".json")

        csv_path = data_path.with_suffix(".csv")

        return {
            "target_name": target_name,
            "target_id": target_id,
            "binning_scheme": "8bpd" if len(npz["e_center"]) == 16 else "custom",
            "n_bins": len(npz["e_center"]),
            "energy_low_GeV": npz["e_low"],
            "energy_high_GeV": npz["e_high"],
            "energy_center_GeV": npz["e_center"],
            "energy_width_GeV": npz["e_width"],
            "exposure_cm2_s": float(npz["exposure"]),
            "n_obs": npz["n_obs"],
            "n_bgd_mean": npz["n_bgd_mean"],
            "flux_diff_obs_cm2_s_GeV": npz["flux_diff_obs"],
            "flux_int_obs_cm2_s": npz["flux_int_obs"],
            "flux_diff_bgd_cm2_s_GeV": npz["flux_diff_bgd"],
            "flux_int_bgd_cm2_s": npz["flux_int_bgd"],
            "pmf_n_photons": npz["pmf_n_photons"] if "pmf_n_photons" in npz else np.array([]),
            "pmf_probabilities": npz["pmf_probabilities"] if "pmf_probabilities" in npz else np.array([]),
            "j_factor": j_data,
            "file_paths": {
                "csv": str(csv_path.resolve()) if csv_path.exists() else "",
                "npz": str(data_path.resolve()),
                "json_meta": str(json_meta_path.resolve()) if (json_meta_path and json_meta_path.exists()) else ""
            }
        }

    def batch_load_targets(self, targets=None, binning="8bpd", save_files=True):
        """
        Auto-scans and batch-loads dSph target dataset files from data/ directory.
        If a preprocessed .npz / metadata .json exists in data/, it loads it directly.
        Otherwise, fetches and saves it to data/.
        """
        if targets is None:
            targets = MADHAT_DWARFS

        results = []
        for t in targets:
            dwarf_id, dwarf_name = self.resolve_target(t)
            safe_name = dwarf_name.lower().replace(" ", "_")
            npz_path = self.output_dir / f"{safe_name}_{binning}.npz"
            if npz_path.exists():
                data = self.load_target_data(npz_path)
            else:
                data = self.fetch_target_data(dwarf_id, binning=binning, save_files=save_files)
            results.append(data)
        return results

    def get_joint_stacked_data(self, top_n=30, full_93=False, binning="8bpd", save_files=True):
        """
        Pre-combines and log-vectorizes energy-flux matrices across all targets
        into a single stacked likelihood matrix (avoiding per-galaxy loops during PINN training).

        Filters catalog to either the top N dSphs with highest J-factor (default top 30)
        or all 93 dSphs.
        """
        if full_93 or (top_n is not None and top_n >= len(MADHAT_DWARFS)):
            selected_ids = list(range(1, len(MADHAT_DWARFS) + 1))
        else:
            # Rank dwarfs by central J-factor descending
            j_ranks = []
            for d_id in range(1, len(MADHAT_DWARFS) + 1):
                j_info = self.get_j_factor(d_id, allow_candidate_estimate=True)
                j_ranks.append((d_id, j_info["J_central_GeV2_cm5"], j_info["log10_J"]))
            j_ranks.sort(key=lambda x: x[1], reverse=True)
            n_select = min(top_n, len(j_ranks)) if top_n is not None else 30
            selected_ids = [item[0] for item in j_ranks[:n_select]]

        # Batch load all selected targets (using disk cache if present)
        loaded_targets = self.batch_load_targets(selected_ids, binning=binning, save_files=save_files)

        num_targets = len(loaded_targets)
        target_names = [t["target_name"] for t in loaded_targets]
        target_ids = [t["target_id"] for t in loaded_targets]

        n_bins = loaded_targets[0]["n_bins"]
        e_low = loaded_targets[0]["energy_low_GeV"]
        e_high = loaded_targets[0]["energy_high_GeV"]
        e_center = loaded_targets[0]["energy_center_GeV"]
        e_width = loaded_targets[0]["energy_width_GeV"]

        # Vectorized stacking across all targets (shape: K x B or K x 1)
        n_obs_stacked = np.stack([t["n_obs"] for t in loaded_targets], axis=0).astype(np.float64)
        n_bgd_stacked = np.stack([t["n_bgd_mean"] for t in loaded_targets], axis=0).astype(np.float64)
        exposure_stacked = np.array([t["exposure_cm2_s"] for t in loaded_targets], dtype=np.float64).reshape(-1, 1)
        j_central_stacked = np.array([t["j_factor"]["J_central_GeV2_cm5"] for t in loaded_targets], dtype=np.float64).reshape(-1, 1)
        log10_j_stacked = np.array([t["j_factor"]["log10_J"] for t in loaded_targets], dtype=np.float64).reshape(-1, 1)
        dj_plus_stacked = np.array([t["j_factor"]["dJ_plus"] for t in loaded_targets], dtype=np.float64).reshape(-1, 1)
        dj_minus_stacked = np.array([t["j_factor"]["dJ_minus"] for t in loaded_targets], dtype=np.float64).reshape(-1, 1)

        # Differential fluxes: (K, B)
        flux_diff_obs = n_obs_stacked / (exposure_stacked * e_width.reshape(1, -1))
        flux_diff_bgd = n_bgd_stacked / (exposure_stacked * e_width.reshape(1, -1))

        # Log10-scale observed flux matrix for data loss
        LOG10_FLOOR = -35.0
        log10_flux_obs = np.log10(np.maximum(flux_diff_obs, 10.0 ** LOG10_FLOOR))

        stacked_dataset = {
            "is_stacked": True,
            "num_targets": num_targets,
            "target_names": target_names,
            "target_ids": target_ids,
            "binning_scheme": binning,
            "n_bins": n_bins,
            "energy_low_GeV": e_low,
            "energy_high_GeV": e_high,
            "energy_center_GeV": e_center,
            "energy_width_GeV": e_width,
            "exposure_cm2_s": exposure_stacked,
            "j_central_GeV2_cm5": j_central_stacked,
            "log10_j": log10_j_stacked,
            "dj_plus": dj_plus_stacked,
            "dj_minus": dj_minus_stacked,
            "n_obs": n_obs_stacked,
            "n_bgd_mean": n_bgd_stacked,
            "flux_diff_obs_cm2_s_GeV": flux_diff_obs,
            "flux_diff_bgd_cm2_s_GeV": flux_diff_bgd,
            "log10_flux_obs": log10_flux_obs,
            "validation_check": {
                "expected_targets": len(selected_ids),
                "loaded_targets": num_targets,
                "is_valid": bool(num_targets == len(selected_ids))
            }
        }

        if save_files:
            stacked_npz_path = self.output_dir / f"stacked_{num_targets}_targets_{binning}.npz"
            np.savez_compressed(
                stacked_npz_path,
                num_targets=num_targets,
                target_names=target_names,
                target_ids=target_ids,
                e_low=e_low,
                e_high=e_high,
                e_center=e_center,
                e_width=e_width,
                exposure=exposure_stacked,
                j_central=j_central_stacked,
                log10_j=log10_j_stacked,
                n_obs=n_obs_stacked,
                n_bgd_mean=n_bgd_stacked,
                flux_diff_obs=flux_diff_obs,
                flux_diff_bgd=flux_diff_bgd,
                log10_flux_obs=log10_flux_obs
            )
            stacked_dataset["file_path"] = str(stacked_npz_path.resolve())

        return stacked_dataset


if __name__ == "__main__":
    import sys
    target_name = sys.argv[1] if len(sys.argv) > 1 else "Draco"
    agent = MADHATDataAgent()
    data = agent.fetch_target_data(target_name)
    print(f"Successfully processed {data['target_name']} (ID: {data['target_id']})")
    print(f"J-factor: log10(J) = {data['j_factor']['log10_J']} +{data['j_factor']['dJ_plus']} -{data['j_factor']['dJ_minus']} GeV^2 cm^-5")
    print(f"Exposure: {data['exposure_cm2_s']:.3e} cm^2 s")
    print(f"Total N_obs: {np.sum(data['n_obs'])}, Total <N_bgd>: {np.sum(data['n_bgd_mean']):.2f}")
    print(f"CSV saved to: {data['file_paths']['csv']}")
    print(f"NPZ saved to: {data['file_paths']['npz']}")

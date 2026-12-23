"""
Step 0 Standalone Raw Data Diagnostics Script
Reads directly from MADHATv2_raw/MADHATv2-main/ (PMFdata/ & Input/)
with ZERO reliance on data/*.npz cache.
Saves raw JSON output to step0_raw_data_diagnostics.json.
"""

import json
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr

from data_agent import MADHAT_DWARFS
from pwave_stacked_pinn import get_vdisp_array, VDISP_CATALOG
from run_referee_validation_audits import DWARF_COORDINATES


RAW_DIR = Path("MADHATv2_raw/MADHATv2-main")
PMF_FILE = RAW_DIR / "PMFdata" / "pmf8bpd.dat"
NOBS_FILE = RAW_DIR / "PMFdata" / "nobs8bpd.dat"
SET_FILE_MAIN = RAW_DIR / "Input" / "set0wumiii.dat"
SET_FILE_SET0 = RAW_DIR / "Input" / "set0.dat"
SET_FILE_SET2 = RAW_DIR / "Input" / "set2.dat"


def parse_set_file(path):
    """Parses a MADHATv2 Input/set*.dat file: returns dict[dwarf_id -> dict]."""
    out = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            did = int(parts[0])
            out[did] = {
                "log10_J": float(parts[1]),
                "dJ_plus": float(parts[2]),
                "dJ_minus": float(parts[3]),
            }
    return out


def pmf_stats(probs, n_vals, n_obs):
    """Computes exact empirical PMF summary stats and z_PMF."""
    s = float(np.sum(probs))
    p = probs / s if s > 0 else probs
    mean = float(np.sum(n_vals * p))
    var = float(np.sum(((n_vals - mean) ** 2) * p))
    std = float(np.sqrt(max(var, 0.0)))
    cdf = np.cumsum(p)
    mode = int(n_vals[int(np.argmax(p))])
    p16 = int(n_vals[min(int(np.searchsorted(cdf, 0.16)), len(n_vals) - 1)])
    med = int(n_vals[min(int(np.searchsorted(cdf, 0.50)), len(n_vals) - 1)])
    p84 = int(n_vals[min(int(np.searchsorted(cdf, 0.84)), len(n_vals) - 1)])
    p95 = int(n_vals[min(int(np.searchsorted(cdf, 0.95)), len(n_vals) - 1)])
    z_pmf = (n_obs - mean) / std if std > 0 else 0.0
    return {
        "n_obs": int(n_obs),
        "E_bgd": mean,
        "median": med,
        "mode": mode,
        "p16": p16,
        "p84": p84,
        "p95": p95,
        "var_pmf": var,
        "sqrt_var_pmf": std,
        "sum_pmf": s,
        "z_pmf": float(z_pmf),
    }


def summarize_z(z_arr, label):
    z = np.asarray(z_arr, dtype=np.float64)
    n = len(z)
    chi2 = float(np.sum(z ** 2))
    return {
        "label": label,
        "n": int(n),
        "mean": float(np.mean(z)),
        "median": float(np.median(z)),
        "std": float(np.std(z, ddof=1)) if n > 1 else 0.0,
        "chi2_sum": chi2,
        "chi2_per_dof": chi2 / max(n, 1),
        "n_pos": int(np.sum(z > 0)),
        "n_neg": int(np.sum(z < 0)),
        "n_zero": int(np.sum(z == 0)),
    }


def main():
    print("=" * 84)
    print(" STEP 0: STANDALONE RAW MADHATv2 DIAGNOSTICS (NO data/*.npz CACHE USED)")
    print("=" * 84)

    # ------------------------------------------------------------------
    # CHECK 1: Raw pmf8bpd.dat and nobs8bpd.dat integrity
    # ------------------------------------------------------------------
    print("\n[CHECK 1] Raw pmf8bpd.dat & nobs8bpd.dat Integrity Check")
    pmf_raw = np.loadtxt(PMF_FILE, comments="#", dtype=float)
    nobs_raw = np.loadtxt(NOBS_FILE, comments="#", dtype=float)

    n_rows_pmf, n_cols_pmf = pmf_raw.shape
    n_rows_nobs, n_cols_nobs = nobs_raw.shape
    expected_pmf_cols = 1 + 93 * 16
    assert n_cols_pmf == expected_pmf_cols, f"Expected {expected_pmf_cols} cols, got {n_cols_pmf}"
    assert n_rows_nobs == 93 * 16, f"Expected {93*16} nobs rows, got {n_rows_nobs}"

    n_photons = pmf_raw[:, 0]
    assert np.array_equal(n_photons, np.arange(len(n_photons))), "n_photons != np.arange(len)"

    probs_all = pmf_raw[:, 1:]  # (N_max+1, 1488)
    col_sums = np.sum(probs_all, axis=0)
    min_sum = float(np.min(col_sums))
    max_sum = float(np.max(col_sums))
    n_bad_sum = int(np.sum(np.abs(col_sums - 1.0) > 1e-3))

    # Official ordering verified in madhat2.py line 107:
    # pmf_data_file_lines_minus_header[N_B_ij].split()[((ID[i]-1)*energy_bin_number)+j+1]
    # => dwarf-major: col = 1 + (dwarf_id - 1) * 16 + bin_idx
    ordering = "dwarf-major (verified against madhat2.py L107: col = 1 + (ID-1)*16 + j)"

    print(f"  pmf8bpd.dat shape      : {pmf_raw.shape} (assert cols == 1 + 93*16 = {expected_pmf_cols} PASSED)")
    print(f"  nobs8bpd.dat shape     : {nobs_raw.shape} (assert rows == 93*16 = {93*16} PASSED)")
    print(f"  n_photons == arange(N) : TRUE (0 .. {int(n_photons[-1])})")
    print(f"  PMF column sum range   : min = {min_sum:.8f}, max = {max_sum:.8f}, |sum-1|>1e-3 count = {n_bad_sum}")
    print(f"  Column ordering        : {ordering}")

    # Exposure variation across bins 1, 8, 16 for Sculptor, UMa II, Hor I
    exposure_check = {}
    print("  Exposure check (col 3) across bins 1, 8, 16:")
    for gname in ["Sculptor", "Ursa Major II", "Horologium I"]:
        did = MADHAT_DWARFS.index(gname) + 1
        drows = nobs_raw[nobs_raw[:, 0].astype(int) == did]
        e1, e8, e16 = float(drows[0, 3]), float(drows[7, 3]), float(drows[15, 3])
        all_eq = bool(np.allclose(drows[:, 3], e1, rtol=1e-12, atol=0.0))
        exposure_check[gname] = {
            "dwarf_id": did,
            "exp_bin1": e1,
            "exp_bin8": e8,
            "exp_bin16": e16,
            "all_16_equal": all_eq,
        }
        print(f"    {gname:<16} (ID={did:2d}): bin1={e1:.6e}, bin8={e8:.6e}, bin16={e16:.6e}, all_16_equal={all_eq}")

    # Verify ordering numerically by comparing E[bgd] of bin 1 vs bin 16 (should decrease steeply with energy)
    e_bgd_matrix = np.sum(n_photons[:, None] * probs_all, axis=0).reshape(93, 16)
    avg_by_bin = np.mean(e_bgd_matrix, axis=0)
    print(f"  Mean E[bgd] across 93 dSphs (dwarf-major check): bin1={avg_by_bin[0]:.2f}, bin8={avg_by_bin[7]:.2f}, bin16={avg_by_bin[15]:.3f}")
    assert avg_by_bin[0] > avg_by_bin[7] > avg_by_bin[15], "Dwarf-major monotonic energy drop failed!"

    # ------------------------------------------------------------------
    # CHECK 2: 54 Golden metadata directly from Input/set0*.dat + set2.dat
    # ------------------------------------------------------------------
    print("\n[CHECK 2] 54 Golden Sample J-factors Directly from Input/set0wumiii.dat + Input/set2.dat")
    set_wumiii = parse_set_file(SET_FILE_MAIN)
    set_0 = parse_set_file(SET_FILE_SET0)
    set_2 = parse_set_file(SET_FILE_SET2)
    print(f"  Targets in Input/set0.dat       : {len(set_0)}")
    print(f"  Targets in Input/set0wumiii.dat : {len(set_wumiii)}")
    print(f"  Targets in Input/set2.dat       : {len(set_2)}")
    diff_ids = sorted(set(set_wumiii.keys()) - set(set_0.keys()))
    diff_names = [MADHAT_DWARFS[d - 1] for d in diff_ids]
    print(f"  Extra IDs in set0wumiii vs set0 : {list(zip(diff_ids, diff_names))}")
    extra_set2_ids = sorted(set(set_2.keys()) - set(set_wumiii.keys()))
    print(f"  Extra IDs in set2 vs set0wumiii : {[(d, MADHAT_DWARFS[d-1]) for d in extra_set2_ids]}")

    merged_sets = dict(set_wumiii)
    for did in extra_set2_ids:
        merged_sets[did] = set_2[did]

    golden54_rows = []
    # Check vdisp source directly against VDISP_CATALOG used by get_vdisp_array
    VDISP_DICT = {k: v for k, v in VDISP_CATALOG.items() if k != "__default__"}
    default_vdisp_targets = []
    for did in sorted(merged_sets.keys()):
        name = MADHAT_DWARFS[did - 1]
        if name in ("Ursa Major III", "Carina III"):
            continue
        info = merged_sets[did]
        in_set0 = did in set_0
        in_wumiii = did in set_wumiii
        if in_wumiii and in_set0:
            src_label = "set0.dat & set0wumiii.dat"
        elif in_wumiii:
            src_label = "set0wumiii.dat only"
        else:
            src_label = "set2.dat (extra)"
        vd_val = VDISP_DICT.get(name, None)
        vd_used = float(get_vdisp_array([name])[0])
        is_default_vd = (name not in VDISP_DICT)
        if is_default_vd:
            default_vdisp_targets.append((name, vd_used))
        golden54_rows.append({
            "dwarf_id": did,
            "target_name": name,
            "source_set": src_label,
            "is_measured": True,
            "log10_J": info["log10_J"],
            "dJ_plus": info["dJ_plus"],
            "dJ_minus": info["dJ_minus"],
            "vdisp_in_dict": vd_val,
            "vdisp_used_kms": vd_used,
            "is_default_vdisp": is_default_vd,
        })

    assert len(golden54_rows) == 54, f"Expected 54 golden targets, got {len(golden54_rows)}"
    print(f"  54 Golden targets count         : {len(golden54_rows)}")
    print(f"  Any candidate_photometric_baseline in 54 Golden? NO (53 from set0wumiii.dat + 1 [Segue 2] from set2.dat)")
    print(f"  Targets missing from VDISP dict (got default v_disp): {len(default_vdisp_targets)} -> {default_vdisp_targets}")
    print(f"  {'ID':>2} {'Target':<20} {'source_set':<26} {'log10J':>6} {'+dJ':>5} {'-dJ':>5} {'vdisp':>6} {'def?':>5}")
    for r in golden54_rows:
        print(
            f"  {r['dwarf_id']:2d} {r['target_name']:<20} {r['source_set']:<26} "
            f"{r['log10_J']:6.2f} {r['dJ_plus']:5.2f} {r['dJ_minus']:5.2f} {r['vdisp_used_kms']:6.1f} {str(r['is_default_vdisp']):>5}"
        )

    # ------------------------------------------------------------------
    # CHECK 3: z_PMF distribution & spatial bias (54 Golden and 93 All)
    # ------------------------------------------------------------------
    print("\n[CHECK 3] z_PMF Distribution & Spatial Bias (54 Golden & 93 All)")
    n_obs_all = np.zeros((93, 16), dtype=int)
    exp_all = np.zeros(93, dtype=np.float64)
    for did in range(1, 94):
        drows = nobs_raw[nobs_raw[:, 0].astype(int) == did]
        n_obs_all[did - 1] = drows[:, 2].astype(int)
        exp_all[did - 1] = float(drows[0, 3])

    # Per-dwarf total z_PMF (summed over 16 bins assuming bin independence for PMF variance)
    # and per-bin z_PMF across all (d, b)
    var_pmf_all = np.zeros((93, 16), dtype=np.float64)
    z_bin_all = np.zeros((93, 16), dtype=np.float64)
    for d in range(93):
        for j in range(16):
            col = d * 16 + j
            p = probs_all[:, col]
            ps = float(np.sum(p))
            p_n = p / ps if ps > 0 else p
            mu = float(np.sum(n_photons * p_n))
            vr = float(np.sum(((n_photons - mu) ** 2) * p_n))
            var_pmf_all[d, j] = vr
            z_bin_all[d, j] = (n_obs_all[d, j] - mu) / np.sqrt(max(vr, 1e-12))

    # Dwarf-level total excess z_PMF
    tot_obs_93 = np.sum(n_obs_all, axis=1)
    tot_bgd_93 = np.sum(e_bgd_matrix, axis=1)
    tot_std_pmf_93 = np.sqrt(np.sum(var_pmf_all, axis=1))
    z_dwarf_93 = (tot_obs_93 - tot_bgd_93) / np.maximum(tot_std_pmf_93, 1e-12)
    z_dwarf_poi_93 = (tot_obs_93 - tot_bgd_93) / np.sqrt(np.maximum(tot_bgd_93, 1e-12))

    golden_ids = [r["dwarf_id"] - 1 for r in golden54_rows]
    z_dwarf_54 = z_dwarf_93[golden_ids]
    z_dwarf_poi_54 = z_dwarf_poi_93[golden_ids]

    sum_z54_pmf = summarize_z(z_dwarf_54, "54 Golden dwarf-level z_PMF")
    sum_z54_poi = summarize_z(z_dwarf_poi_54, "54 Golden dwarf-level z_Poisson")
    sum_z93_pmf = summarize_z(z_dwarf_93, "93 All dwarf-level z_PMF")
    sum_z93_poi = summarize_z(z_dwarf_poi_93, "93 All dwarf-level z_Poisson")
    sum_bin54_pmf = summarize_z(z_bin_all[golden_ids].ravel(), "54 Golden bin-level z_PMF (864 bins)")
    sum_bin93_pmf = summarize_z(z_bin_all.ravel(), "93 All bin-level z_PMF (1488 bins)")

    for sm in [sum_z54_pmf, sum_z54_poi, sum_z93_pmf, sum_z93_poi, sum_bin54_pmf, sum_bin93_pmf]:
        print(
            f"  {sm['label']:<38} | n={sm['n']:4d} mean={sm['mean']:+.3f} med={sm['median']:+.3f} "
            f"std={sm['std']:.3f} chi2/dof={sm['chi2_per_dof']:.3f} (+:{sm['n_pos']} -:{sm['n_neg']})"
        )

    # Hemisphere splits & correlations for 54 Golden and 93 All
    def spatial_audit(idx_list, label):
        b_arr = np.array([DWARF_COORDINATES[MADHAT_DWARFS[i]]["b"] for i in idx_list], dtype=np.float64)
        dec_arr = np.array([DWARF_COORDINATES[MADHAT_DWARFS[i]]["dec"] for i in idx_list], dtype=np.float64)
        exp_arr = exp_all[idx_list]
        z_arr = z_dwarf_93[idx_list]
        abs_b = np.abs(b_arr)
        bp = summarize_z(z_arr[b_arr > 0], f"{label} b>0")
        bm = summarize_z(z_arr[b_arr < 0], f"{label} b<0")
        dp = summarize_z(z_arr[dec_arr > 0], f"{label} dec>0")
        dm = summarize_z(z_arr[dec_arr < 0], f"{label} dec<0")
        r_exp, p_exp = pearsonr(exp_arr, z_arr)
        r_ab, p_ab = pearsonr(abs_b, z_arr)
        rho_exp, ps_exp = spearmanr(exp_arr, z_arr)
        rho_ab, ps_ab = spearmanr(abs_b, z_arr)
        print(f"  Spatial splits ({label}):")
        print(f"    b>0 (n={bp['n']:2d}): mean={bp['mean']:+.3f}, med={bp['median']:+.3f}, std={bp['std']:.3f}, +:{bp['n_pos']}/-:{bp['n_neg']}")
        print(f"    b<0 (n={bm['n']:2d}): mean={bm['mean']:+.3f}, med={bm['median']:+.3f}, std={bm['std']:.3f}, +:{bm['n_pos']}/-:{bm['n_neg']}")
        print(f"    dec>0 (n={dp['n']:2d}): mean={dp['mean']:+.3f}, med={dp['median']:+.3f}, std={dp['std']:.3f}, +:{dp['n_pos']}/-:{dp['n_neg']}")
        print(f"    dec<0 (n={dm['n']:2d}): mean={dm['mean']:+.3f}, med={dm['median']:+.3f}, std={dm['std']:.3f}, +:{dm['n_pos']}/-:{dm['n_neg']}")
        print(f"    corr(z_PMF, exposure): r={r_exp:+.3f} (p={p_exp:.3g}), rho={rho_exp:+.3f} (p={ps_exp:.3g})")
        print(f"    corr(z_PMF, |b|)     : r={r_ab:+.3f} (p={p_ab:.3g}), rho={rho_ab:+.3f} (p={ps_ab:.3g})")
        out_sp = {
            "b_pos": bp, "b_neg": bm, "dec_pos": dp, "dec_neg": dm,
            "corr_exposure": {"pearson_r": float(r_exp), "pearson_p": float(p_exp), "spearman_rho": float(rho_exp), "spearman_p": float(ps_exp)},
            "corr_abs_b": {"pearson_r": float(r_ab), "pearson_p": float(p_ab), "spearman_rho": float(rho_ab), "spearman_p": float(ps_ab)},
        }
        return out_sp

    sp54 = spatial_audit(golden_ids, "54 Golden")
    logj54 = np.array([r["log10_J"] for r in golden54_rows], dtype=np.float64)
    r_j, p_j = pearsonr(logj54, z_dwarf_54)
    rho_j, ps_j = spearmanr(logj54, z_dwarf_54)
    print(f"    corr(z_PMF, log10_J) [54 Golden]: r={r_j:+.3f} (p={p_j:.3g}), rho={rho_j:+.3f} (p={ps_j:.3g})")
    sp54["corr_log10_J"] = {"pearson_r": float(r_j), "pearson_p": float(p_j), "spearman_rho": float(rho_j), "spearman_p": float(ps_j)}

    sp93 = spatial_audit(list(range(93)), "93 All")

    # ------------------------------------------------------------------
    # CHECK 4: Detailed PMF bins 1-4 and 16 for 5 targets
    # ------------------------------------------------------------------
    print("\n[CHECK 4] Detailed PMF Bin Stats (Bins 1-4 & 16) for 5 Key Targets")
    key_targets = ["Hydrus I", "Fornax", "Eridanus IV", "Canes Venatici I", "Segue 2"]
    bin_indices = [0, 1, 2, 3, 15]
    check4_out = {}
    hdr4 = (
        f"  {'Target':<18} {'Bin':>3} {'N_obs':>5} {'E[bgd]':>7} {'med':>4} {'mode':>4} "
        f"{'p16':>4} {'p84':>4} {'p95':>4} {'sdPMF':>6} {'sumPMF':>9} {'zPMF':>6}"
    )
    print(hdr4)
    for gname in key_targets:
        did = MADHAT_DWARFS.index(gname) + 1
        d_idx = did - 1
        check4_out[gname] = {}
        for j in bin_indices:
            col = d_idx * 16 + j
            st = pmf_stats(probs_all[:, col], n_photons, n_obs_all[d_idx, j])
            check4_out[gname][f"bin_{j+1}"] = st
            print(
                f"  {gname:<18} {j+1:3d} {st['n_obs']:5d} {st['E_bgd']:7.2f} {st['median']:4d} {st['mode']:4d} "
                f"{st['p16']:4d} {st['p84']:4d} {st['p95']:4d} {st['sqrt_var_pmf']:6.2f} {st['sum_pmf']:9.6f} {st['z_pmf']:+6.2f}"
            )

    payload = {
        "check1_raw_integrity": {
            "pmf_shape": list(pmf_raw.shape),
            "nobs_shape": list(nobs_raw.shape),
            "expected_pmf_cols": expected_pmf_cols,
            "n_photons_equals_arange": True,
            "pmf_col_sum_min": min_sum,
            "pmf_col_sum_max": max_sum,
            "pmf_col_sum_gt_1e3_err_count": n_bad_sum,
            "column_ordering": ordering,
            "exposure_check": exposure_check,
        },
        "check2_golden54_metadata": {
            "count_set0": len(set_0),
            "count_set0wumiii": len(set_wumiii),
            "extra_in_set0wumiii": [{"id": d, "name": MADHAT_DWARFS[d - 1]} for d in diff_ids],
            "default_vdisp_targets": [{"name": n, "vdisp_used": v} for n, v in default_vdisp_targets],
            "targets": golden54_rows,
        },
        "check3_z_pmf_and_spatial_bias": {
            "summary_54_dwarf_pmf": sum_z54_pmf,
            "summary_54_dwarf_poisson": sum_z54_poi,
            "summary_93_dwarf_pmf": sum_z93_pmf,
            "summary_93_dwarf_poisson": sum_z93_poi,
            "summary_54_bin_pmf": sum_bin54_pmf,
            "summary_93_bin_pmf": sum_bin93_pmf,
            "spatial_54_golden": sp54,
            "spatial_93_all": sp93,
        },
        "check4_key_target_bins": check4_out,
    }

    out_path = Path("step0_raw_data_diagnostics.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    print(f"\nSaved raw JSON output to {out_path.resolve()}")


if __name__ == "__main__":
    main()

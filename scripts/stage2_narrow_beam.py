"""Stage 2: check GEANT4 photon attenuation in water against NIST. Simulated data.

Run:  python scripts/stage2_narrow_beam.py [output folder]      (needs GATE)
Writes stage2.json and stage2_narrow_beam.png (default folder: results/stage2)

A thin beam of one energy crosses 10 cm of water. If a fraction T passes without
interacting, then mu = -ln(T) / thickness. Four runs with different seeds are made at
each energy, 250,000 photons each.

Pass marks: the difference from NIST is within 2% at every energy, and the
statistical error is below 0.5%.
"""
import json
import math
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import gate_runs, nist  # noqa: E402

THICKNESS_CM, DENSITY = 10.0, 1.0  # water, 1 g/cm3
RUNS, PHOTONS = 4, 250_000


def mu_over_rho(count, photons):
    """mu/rho in cm2/g and its statistical error (binomial counting)."""
    passed = count / photons
    value = -math.log(passed) / (THICKNESS_CM * DENSITY)
    return value, math.sqrt((1 - passed) / (passed * photons)) / (THICKNESS_CM * DENSITY)


def run(workers=2):
    start = time.time()
    jobs = [dict(energy_kev=e, photons=PHOTONS, seed=2000 + 10 * i + k, thickness_mm=10 * THICKNESS_CM)
            for i, e in enumerate(nist.KEV) for k in range(RUNS)]
    done = gate_runs.run_jobs(gate_runs.narrow_beam, jobs, workers)
    rows = []
    for energy, reference in zip(nist.KEV, nist.MU_RHO["water"]):
        group = [r for r in done if r["energy_kev"] == energy]
        photons = sum(r["photons"] for r in group)
        total = {k: sum(r[k] for r in group) for k in ("unscattered", "small", "wide")}
        value, error = mu_over_rho(total["unscattered"], photons)
        singles = [mu_over_rho(r["unscattered"], r["photons"])[0] for r in group]
        mean = sum(singles) / RUNS
        spread = math.sqrt(sum((s - mean) ** 2 for s in singles) / (RUNS - 1)) / math.sqrt(RUNS)
        difference, difference_error = 100 * (value / reference - 1), 100 * error / reference
        rows.append(dict(
            energy_kev=energy, photons=photons, counts=total, nist_cm2_per_g=reference,
            geant4_cm2_per_g=value, statistical_error_cm2_per_g=error,
            statistical_error_percent=100 * error / value, error_from_spread_of_runs_percent=100 * spread / value,
            difference_percent=difference, difference_1sigma_percent=difference_error,
            all_photons_small_detector_cm2_per_g=mu_over_rho(total["small"], photons)[0],
            all_photons_wide_detector_cm2_per_g=mu_over_rho(total["wide"], photons)[0],
            passed=bool(abs(difference) <= 2 and 100 * error / value < 0.5)))
    chi2 = sum((r["difference_percent"] / r["difference_1sigma_percent"]) ** 2 for r in rows)
    return dict(label="SIMULATED (GEANT4 through GATE 10)", physics_list=gate_runs.PHYSICS,
                versions={p: version(p) for p in ("opengate", "opengate-core")},
                water_cm=THICKNESS_CM, runs_per_energy=RUNS, passed=all(r["passed"] for r in rows),
                largest_difference_percent=max((r["difference_percent"] for r in rows), key=abs),
                chi2_statistical_errors_only=chi2, number_of_energies=len(rows), rows=rows,
                seconds=round(time.time() - start, 1), workers=workers)


def figure(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
    rows = result["rows"]
    x = [r["energy_kev"] for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained")
    a.plot(x, [r["nist_cm2_per_g"] for r in rows], "-", color="#6B6B6B", lw=1.5, label="NIST")
    a.plot(x, [r["geant4_cm2_per_g"] for r in rows], "o", color="#0072B2", ms=5, label="GEANT4, unscattered photons")
    a.plot(x, [r["all_photons_wide_detector_cm2_per_g"] for r in rows], "s", mfc="white", color="#D55E00", ms=5,
           label="GEANT4, all photons, wide detector")
    a.set(title="Attenuation of 10 cm of water (simulated)", xlabel="Photon energy (keV)", ylabel="Mass attenuation (cm²/g)",
          xlim=(22, 158), ylim=(0, 0.52), xticks=[30, 60, 90, 120, 150], yticks=[0, 0.1, 0.2, 0.3, 0.4])
    a.legend(loc="upper right")
    b.axhspan(-2, 2, color="#E6E6E6", lw=0, label="Pass range (±2%)")
    b.axhline(0, color="#6B6B6B", lw=0.8)
    b.errorbar(x, [r["difference_percent"] for r in rows], yerr=[r["difference_1sigma_percent"] for r in rows],
               fmt="o", color="#0072B2", ms=4, capsize=2.5, lw=1.2, label="GEANT4 (±1 standard error)")
    b.set(title="Difference from NIST (simulated)", xlabel="Photon energy (keV)", ylabel="Difference (%)", xlim=(22, 158),
          ylim=(-2.6, 4.4), xticks=[30, 60, 90, 120, 150], yticks=[-2, -1, 0, 1, 2])
    b.legend(loc="upper right")
    fig.savefig(path, dpi=300)
    return fig


def main(out=None):
    out = Path(out) if out else ROOT / "results" / "stage2"
    out.mkdir(parents=True, exist_ok=True)
    result = run()
    (out / "stage2.json").write_text(json.dumps(result, indent=2))
    figure(result, out / "stage2_narrow_beam.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:2])

# Certified Replacement of Data-Enabled Predictive Control by Piecewise-Affine Laws from Noisy Input-Output Data

Code and data for the paper by A. Vaca, F. Giannini, K. Vaca and F. Pupo. The package `certdeepc` builds the explicit DeePC law from noisy input-output data, encloses the predictors compatible with the data (one polytope or ellipsoid per output), and certifies continuous piecewise-affine laws (DeePC, saturated linear laws, ReLU networks) with the Lyapunov function `U = V + xi' W xi`. The scripts in `experiments/` produce every table and figure of the paper; `results/` holds their outputs and the laws they certify.

There are two versions of the paper, with the same results and proofs:

- letter: submitted to the IEEE Control Systems Letters (link: to be added);
- extended version, with additional experiments and implementation details in the appendices: arXiv (link: to be added).

## Install

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Only open-source solvers are used: HiGHS (through SciPy), Clarabel, SCS, Qhull and cdd.

## Reproduction

There are three levels, from seconds to days.

**Level 1: numbers of the paper from the stored results (seconds).**

```
python paper_numbers.py            # all the numbers; "python paper_numbers.py L-CSS" or "arXiv" for one version
```

Every number of the paper is recomputed from `results/*.json` and printed next to the value in the paper, with its source file and the version in which it appears (`both` or `arXiv`). A few statements in the paper are bounds (for instance "within 0.4 %" or "kappa' >= 0.363"); they are checked as bounds.

**Level 2: certificates re-run from the stored laws (minutes).**

```
cd experiments
python reverify.py two_outputs     # one realization, three laws, about 1 min
python reverify.py order3          # one realization, ten certificates, about 7 min
python reverify.py order2          # all 60 certificates of Table I at 0.1 %, about 4 min
```

The explicit laws, data and predictor sets are loaded from `results/laws` (npz files; networks as JSON) and every certificate is computed again. The script compares the certified level, the certified area or fraction of the domain and the lower bound kappa' with the stored results and fails if a relative difference exceeds 1e-3.

**Level 3: full recomputation (days).**

Set `CERTDEEPC_RECOMPUTE=1` and run the scripts listed below. The laws are then computed from the data and cached in `cache/`; results are written to `results/` without overwriting (`name_2.json`, ...). `CERTDEEPC_RESULTS` and `CERTDEEPC_CACHE` redirect the output folders.

The certificates rest on LPs, SDPs and a QP solved in floating point, and the noise ceilings come from bisections whose verdict at the boundary depends on the last digits. With another CPU, BLAS or number of threads, a recomputed number may differ in its last digit, and a ceiling may move by one bisection step. The criterion for level 3 is that every number falls within the ranges given in the paper (worst case and median over realizations), not that it matches to all digits.

The two-output laws for noise levels other than 0.1 % (373 MB) are not in this repository. They are archived on Zenodo (DOI: to be added); unpack them into `zenodo/laws/two_outputs` to skip their recomputation.

## Environment of the paper

- CPU: Intel Core i7-11800H, 2.30 GHz, 8 cores (16 threads); Windows 11.
- Python 3.11.0; exact package versions in `requirements.txt`.
- Single-output examples (orders 2 and 3): `OPENBLAS_NUM_THREADS=16` (the default set in `experiments/common.py`) and 10 worker processes (`CERTDEEPC_PROCESSES`).
- Two-output examples: `OPENBLAS_NUM_THREADS=1` and 10 worker processes.
- Timings of Sec. V (`timing.py`): one thread.

## Tables and figures

| Paper | Script (in `experiments/`) | Results (in `results/`) |
|---|---|---|
| Rank test (Sec. II) | `audit_checks.py rank`, `mimo_audit_checks.py` | `single_output/gaps_rank.json`, `two_outputs/m8_gaps.json` |
| Orthants, width of the predictor set (Sec. III) | `audit_checks.py orthants`, `vertex_checks.py exact2`, `vertex_checks.py exact3` | `single_output/gaps_orthants.json`, `exact_vertices2.json`, `exact_vertices3.json` |
| Nominal case (Sec. V) | `nominal.py`, `order3.py nominal` | `single_output/nominal.json`, `order3_nominal.json` |
| Predictor set with noise (Sec. V) | `noise_chain.py`, `audit_checks.py volume` | `single_output/chain_noise.json`, `gaps_volume.json` |
| Table I, area and fraction at 0.1 % | `memory_matrix.py table2`, `memory_matrix.py table3 0.005 ...` | `single_output/w1_table2.json`, `w1_table3_*.json` |
| Table I, noise ceilings | `memory_matrix.py ceiling2 <kappa\|diag\|full> <ellipsoid\|vertices>`, `vertex_checks.py ceiling2 <seed> full`, `memory_matrix.py table3 <v> ...` | `single_output/w1_ceiling2_*.json`, `vertices_ceiling2_*.json`, `w1_table3_*.json` |
| Table I, summary | `memory_matrix.py summary` | `single_output/w1_summary_3.json` |
| kappa' and lambda_min(W) | `memory_matrix.py eigval`, `memory_matrix.py nets` | `single_output/w1_eigvals.json`, `w1_nets.json` |
| Table II | `audit_checks.py regions`, `law_size.py nets`, `memory_matrix.py table2`, `memory_matrix.py table3`, `mimo_two_inputs.py base` | `single_output/gaps_regions.json`, `size_nets_noise_*.json`, `w1_table2.json`, `w1_table3_*.json`, `two_outputs/m6_base.json` |
| Two outputs, m = 1 | `mimo_laws.py base`, `mimo_laws.py ceiling <pct ...>` | `two_outputs/m3_base.json`, `m3_ceiling*.json` |
| Two outputs, m = 2 | `mimo_two_inputs.py base`, `mimo_two_inputs.py ceiling <pct ...>` | `two_outputs/m6_*.json` |
| ReLU networks | `memory_matrix.py nets`, `network_deviation.py` | `single_output/w1_nets.json`, `siso_deviation_Sc.json` |
| What the law decides, cost | `law_sweep.py`, `closed_loop_cost.py`, `audit_checks.py rho` | `single_output/law_sweep.json`, `cost_loop.json`, `gaps_rho_2.json` |
| True plant and online noise | `memory_matrix.py plant`, `memory_matrix.py online`, `online_noise_dpc.py`, `mimo_online.py <m>` | `single_output/w1_plant.json`, `w1_online.json`, `online_noise.json`, `two_outputs/m7_online_m*.json` |
| Comparison with quadratic Lyapunov functions | `comparison_zcx_mpc.py zcx` (margin set by `CERTDEEPC_MARGIN_ZCX`, default 1e-7) | `single_output/comparison_zcx_m1e-0{6,7,8}.json` |
| Least-squares MPC, timings | `comparison_zcx_mpc.py mpc`, `timing.py` | `single_output/comparison_mpc.json`, `cost.json` |
| Complete explicit laws: closure by adjacency, facets paired and sum of volumes (Sec. IV-D) | `complete_laws.py`, `complete_laws.py fresh`, `coverage_checks.py laws`, `coverage_checks.py networks` | `single_output/laws_coverage.json`, `laws_fresh.json`, `coverage_laws.json`, `coverage_networks.json` |
| Window shorter than the lag (Assumption 1) | `lag_too_short.py` | `single_output/lag_too_short.json` |
| Process disturbance (Prop. 1, Sec. V; App. VI) | `process_disturbance.py` | `single_output/process_disturbance.json` |
| Synthesized quadratic and piecewise-quadratic Lyapunov functions (Sec. V; App. VII) | `pwq_baseline.py order2`, `order3`, `ceiling3` | `single_output/pwq_order2.json`, `pwq_order3.json`, `pwq_ceiling3.json` |
| Evaluation of the laws, affine pieces of the DeePC law (Table II; App. II) | `evaluation_times.py` | `single_output/evaluation_times.json` |
| Amount of data and more realizations (App. III) | `data_and_realizations.py amount`, `realizations` | `single_output/data_amount.json`, `realizations_area.json`, `vertices_ceiling2_full_s40{6..10}.json` |
| Certified fraction against noise (App. III) | `data_and_realizations.py curve2`, `curve3`, `fig_curves.py` | `single_output/curve_order2.json`, `curve_order3.json`, `figures/curves.pdf` |
| Figure of the certified sets | `fig_sets.py` | `figures/certified_sets.pdf` |

The overview figure of the extended version is a diagram and has no data. Appendices are those of the extended version.

## Tests

```
pytest tests
```

The smoke test builds the explicit DeePC law of order 2 from exact data, certifies it on the whole domain and compares the result with `results/single_output/nominal.json` (under a minute). `test_coverage.py` checks that the coverage test accepts a partition of a box and finds a missing region and a gap of width 1e-5.

## How to cite

```
@article{vaca2026certified,
  author  = {Vaca, Alexis and Giannini, Francesco and Vaca, Kerly and Pupo, Francesco},
  title   = {Certified Replacement of Data-Enabled Predictive Control by Piecewise-Affine Laws from Noisy Input--Output Data},
  journal = {IEEE Control Systems Letters},
  note    = {Submitted},
  year    = {2026}
}
```

Code and data: https://github.com/AlexisVB01/certified-deepc, archived on Zenodo (DOI: to be added).

## License

MIT, see `LICENSE`.

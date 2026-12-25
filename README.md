# Certified Replacement of Data-Enabled Predictive Control by Piecewise-Affine Laws from Noisy Input-Output Data

Code and data for the paper by A. Vaca, F. Giannini, K. Vaca and F. Pupo. The package `certdeepc` builds the explicit DeePC law from noisy input-output data, encloses the predictors compatible with the data (one polytope or ellipsoid per output), and certifies continuous piecewise-affine laws (DeePC, saturated linear laws, ReLU networks) with the Lyapunov function `U = V + xi' W xi`. The scripts in `experiments/` produce every table and figure of the paper; `results/` holds their outputs and the laws they certify.

There are two versions of the paper, with the same results and proofs:

- letter: submitted to the IEEE Control Systems Letters (link: to be added);
- extended version, with additional experiments and implementation details in the appendices: arXiv (link: to be added).

Release v1.0.1 has all the results of both versions. Changes since v1.0.0, which had those of the letter:

- the matrices of the cell LMIs in the thin regions of V are formed with 60 digits; every certificate was verified again and none was lost (see "Thin regions" below);
- the results that appear only in the appendices of the extended version, and their checks in `paper_numbers.py`;
- `comparison_mpc.json`, computed again with the complete explicit laws: the area quoted in the extended version (0.613 of X_0) does not change;
- `mimo_online.py` keeps the partial results of the new designs apart from those of the W in force;
- `sensitivity_W.py` no longer reads the files of the new designs as the certificates in force; the table that it had produced was right.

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
python paper_numbers.py L-CSS      # the letter; "arXiv" for the extended version, no argument for both
```

The numbers of the paper are recomputed from `results/*.json` and printed next to the value in the paper, with its source file and the version in which it appears (`both`, `L-CSS` or `arXiv`). A few statements in the paper are bounds (for instance "within 0.4 %" or "kappa' >= 0.321"); they are checked as bounds.

**Level 2: certificates re-run from the stored laws (minutes).**

```
cd experiments
python reverify.py two_outputs     # one realization, three laws, about 1 min
python reverify.py order3          # one realization, ten certificates, about 7 min
python reverify.py order2          # all 60 certificates of Table I at 0.1 %, about 4 min
python reverify.py tanks           # quadruple tank, one realization, three laws, about 1 min
```

The explicit laws, data and predictor sets are loaded from `results/laws` (npz files; networks as JSON) and every certificate is computed again. The script compares the certified level, the certified area or fraction of the domain and the lower bound kappa' with the stored results and fails if a relative difference exceeds 1e-3.

**Level 3: full recomputation (days).**

Set `CERTDEEPC_RECOMPUTE=1` and run the scripts listed below. The laws are then computed from the data and cached in `cache/`; results are written to `results/` without overwriting (`name_2.json`, ...). `CERTDEEPC_RESULTS` and `CERTDEEPC_CACHE` redirect the output folders.

The certificates rest on LPs, SDPs and a QP solved in floating point, and the noise ceilings come from bisections whose verdict at the boundary depends on the last digits. With another CPU, BLAS or number of threads, a recomputed number may differ in its last digit, and a ceiling may move by one bisection step. The criterion for level 3 is that every number falls within the ranges given in the paper (worst case and median over realizations), not that it matches to all digits.

**Comparing certificates.** The published certified sets are {U <= 0.995 c}, where c is the level found by bisection. When a certificate is repeated with the same W, the published set is reproduced if the new c is at least 0.995 times the stored one. W is proposed offline by an SDP (`design_W`), whose solution depends on the solver and on the number of threads; the certificate is the verification with W fixed. All the W used are in this repository: the W of every certificate (or the matrices P of the synthesized functions) is stored in `results/*/matrices/<result>.npz`, under the same keys as in `<result>.json`, so that a set can be verified without repeating the design. The standard diagonal W needs no file, because it is a formula (Sec. IV-B).

**Solver messages.** HiGHS may print "Solve error" and CVXPY "Solution may be inaccurate"; neither decides a certificate. The LPs with the first message remove redundant rows of a cell. They are solved again with bounds of 1e3 on the variables, and a row stays if its LP is still not solved, so the cell is unchanged. In the tests (Y) and (I), an LP without solution counts as a failed test. The second message comes from the design of W, which is only a proposal (with the stored W it is not solved). The SDP of a cell is accepted only if its normalized margin exceeds 1e-7.

**Thin regions.** Where the active rows of the DeePC problem are nearly dependent, the regions of V are very thin and the coefficients of V reach 1e14 there, while V stays of the order of 100. Release v1.0.0 formed the matrices of the cell LMIs from these coefficients in double precision, and in a few cells the rounding error exceeded the threshold 1e-7 of the margin. The forms are now kept with 60 digits, and the matrix of a cell is computed in the coordinates of the cell, with 60 digits whenever the bound of its rounding error exceeds 1e-9 of its largest entry (`certdeepc.forms`). The laws, the W and the synthesized piecewise-quadratic functions do not change.

**Law of the MPC comparison.** With the exact trajectories of a model, some rows of the constraints are linear combinations of others, several constraints meet in one facet, and the closure by adjacency can leave facets open and miss facets of the domain. `comparison_zcx_mpc.py mpc` adds the missing facets of the domain with Farkas certificates of the windows without region (`certdeepc.comparison.complete_domain`) and requires that the volumes of the regions add up to the volume of the domain; the levels are those of release v1.0.0. The closure of every other law with a certificate in the paper has no open facet. Of the 182 laws of the noise bisections of order 2, one at an intermediate level (realization 403, 0.559 %), which is not a reported ceiling, has two open facets, with a relative volume error of 1e-13.

**Second verification.** All the certificates of both versions that use V were verified again with these matrices, with the stored laws and W: 2513 levels c, those tried in the bisections included, of which none falls below the published set (the largest relative change of c is 2.4e-4). `results/second_verification.json` has both values of every quantity and `compare_runs.py` makes the comparison. The certificates, times and shares of cells that need an SDP stored in `results/` and printed in the paper are those of this second run, that is, of the code of this release; those of the first run are in release v1.0.0. The 385 certificates of the sensitivity table (App. IV), which have newly designed W, were also verified again, with the same result (largest change 2.3e-4; both values in `results/second_verification_new_W.json`); the remaining 211 entries of `redesign.json`, at other noise levels or for other plants, are not used in the paper and are those of the first run. `results/strict_threshold.json` has the certificates of Table I at 0.1 % with the threshold 1e-6 instead of 1e-7 (`CERTDEEPC_MARGIN=1e-6`): one level of 96 is lower, by 0.7 %, and no printed area or fraction changes.

**Which W is used.** W is proposed offline by an SDP; the certificate is the verification with W fixed; all the W used are in the repository. `design_W` solves the SDP with the windows of the whole domain and, if it is infeasible, with those with V <= c_v for c_v = 60, 40, 25, 15, 10, 6, 3; the first W found is kept, without looking at the set that it certifies. One rule holds for every certificate (`certdeepc.storage.proposals`): a certificate published in the first version of the results (commit aa418ff) with its W, now in `results/W_published.json`, keeps this W while it is still valid with the complete explicit laws; W is designed again only if none was stored or if the stored one gives no certificate. With `CERTDEEPC_DESIGN=1` every W is designed again.

New designs under this rule: the ceilings of order 2 with an optimized diagonal W (same figures) and with the full W and the ellipsoid (2.90 %; 3.15 % in the first version, whose W had not been stored), DeePC with online noise in order 2 (now with the full W, as the other laws: 5 of 5 realizations; the first version used the standard diagonal W and the incomplete laws, 3 of 5; with the complete laws the diagonal W also gives 5 of 5, `online_noise.json`), and the experiments that were not in the first version.

**How many W were tried.** No W was chosen by the size of the set that it certifies, but the rule was fixed after every W had been designed again with the complete laws, so it was adopted knowing both results. `results/redesign.json` has the new designs, with their W, and `sensitivity_W.py` compares them with the ones in force:

| Case | Proposals | Result with each one |
|---|---|---|
| Networks of order 2 at 3.52 % (45) | 4 | stored W: 45 of 45 certified on at least 30 % of the domain; new design with an error in the gain at the origin, stopped after 22 networks: 17 certified; corrected design (`memory_matrix.py nets design`): 44 of 45; samples restricted to V <= 40, computed only to keep the better of the last two, discarded: 45 of 45 |
| Ceilings with m = 2 (45) | 2 | stored W: 1.1 %; new design, stopped before the end (`mimo_two_inputs.py design 0.6:401 1.1` repeats its critical cases): one law certifies less than 30 % at 1.1 %, so the ceiling would be 1.0 % |
| All the other certificates with a stored W | 2 | table of `sensitivity_W.py` |

The first implementation of `design_W` took the linear term of a network as its gain at the origin and left out the neurons that are active there. The stored W of the networks were designed with it. This does not affect the validity of any certificate: W is only a proposal, and the verification uses the exact pieces of the network.

The number of sampled windows also changes W: 4e4 in Table I, 6e4 in the amount of data and in the ceilings with vertices. At 0.1 %, order 2, vertices, they give 0.636-0.638 and 0.641-0.642 of X_0. In the amount of data, the row with 768 experiments at 0.1 % is the case of Table I and keeps its W.

**Certified fractions.** The total is always the whole domain, computed with the complete laws. Areas in percent of the domain are counted on a grid of side 0.1 of the state plane with 2e5 sampled windows; `area_exact` in `w1_nets.json` is the same ratio computed by SOCPs. Areas relative to X_0 are exact (SOCPs), except in `candidate_costs.py`, where both candidates are measured on the grid.

`results/laws` has the laws of order 2 with exact data and at 0.1 % (at other noise levels they are computed in seconds), those of order 3, the two-output laws with m = 1 at 0.1 % and the quadruple tank at 0.1 % (realization 401). The other two-output laws (m = 2, m = 1 at other noise levels, and realizations 402 and 403 of the tank; 406 MB) are not in this repository. They are archived on Zenodo (DOI: to be added); unpack them into `zenodo/laws/two_outputs` to skip their recomputation.

## Environment of the paper

- CPU: Intel Core i7-11800H, 2.30 GHz, 8 cores (16 threads); Windows 11.
- Python 3.11.0; exact package versions in `requirements.txt`.
- Single-output examples (orders 2 and 3): `OPENBLAS_NUM_THREADS=16` (the default set in `experiments/common.py`) and 10 worker processes (`CERTDEEPC_PROCESSES`).
- Two-output examples: `OPENBLAS_NUM_THREADS=1` and 10 worker processes.
- Timings of Sec. V (`timing.py`): one thread.

## Tables and figures

| Paper | Script (in `experiments/`) | Results (in `results/`) |
|---|---|---|
| Rank test (Sec. II; App. X) | `audit_checks.py rank`, `mimo_audit_checks.py` | `single_output/gaps_rank.json`, `two_outputs/m8_gaps.json` |
| Orthants, width of the predictor set (Sec. III) | `audit_checks.py orthants`, `vertex_checks.py exact2`, `vertex_checks.py exact3 0.0025,0.0075` | `single_output/gaps_orthants.json`, `exact_vertices2.json`, `exact_vertices3.json` |
| Nominal case (Sec. V) | `nominal.py`, `order3.py nominal` | `single_output/nominal.json`, `order3_nominal.json` |
| Predictor set with noise (Sec. V) | `noise_chain.py`, `audit_checks.py volume` | `single_output/chain_noise.json`, `gaps_volume.json` |
| Table I, area and fraction at 0.1 % | `memory_matrix.py table2`, `memory_matrix.py table3 0.005 ...` | `single_output/w1_table2.json`, `w1_table3_*.json` |
| Table I, noise ceilings | `memory_matrix.py ceiling2 <kappa\|diag\|full> <ellipsoid\|vertices>`, `vertex_checks.py ceiling2 <seed> full`, `memory_matrix.py table3 <v> ...` | `single_output/w1_ceiling2_*.json`, `vertices_ceiling2_*.json`, `w1_table3_*.json` |
| The chain does not read the plant: same W and c with its matrices set to NaN (Sec. V) | `memory_matrix.py leak` | `single_output/w1_leak.json` |
| Table I, summary | `memory_matrix.py summary` | `single_output/w1_summary.json` |
| kappa' and lambda_min(W) | `memory_matrix.py eigval`, `memory_matrix.py nets` | `single_output/w1_eigvals.json`, `w1_nets.json` |
| Table II | `audit_checks.py regions`, `law_size.py nets 2n5 2n10 2n20 2n30 3n7 3n10 3n20 3n30` with `CERTDEEPC_NOISE=1`, `memory_matrix.py table2`, `memory_matrix.py table3`, `mimo_two_inputs.py base` | `single_output/gaps_regions.json`, `size_nets_noise_*.json`, `w1_table2.json`, `w1_table3_*.json`, `two_outputs/m6_base.json` |
| Two outputs, m = 1 (App. IX) | `mimo_laws.py base`, `mimo_laws.py ceiling <pct ...>` | `two_outputs/m3_base.json`, `m3_ceiling*.json` |
| Two outputs, m = 2 (App. IX) | `mimo_two_inputs.py base`, `mimo_two_inputs.py ceiling <pct ...>` | `two_outputs/m6_*.json` |
| Quadruple tank (Sec. V) | `four_tanks.py base P- 0.1`, `four_tanks.py pwq P- 0.1 1800`, `four_tanks.py nonlinear P- 0.1`, `four_tanks.py rank P-`; noise ceilings and nonminimum-phase point (App. IX): `four_tanks.py base P- <0.3\|0.4\|0.5>`, `four_tanks.py base P+ 0.1`, `four_tanks.py nonlinear P+ 0.1`; model in `quadruple_tank.py` (Johansson 2000, with the corrections of Roinila et al. 2008) | `two_outputs/tanks_*.json` |
| ReLU networks | `memory_matrix.py nets`, `network_deviation.py` | `single_output/w1_nets.json`, `siso_deviation_Sc.json` |
| Other proposals of W (App. IV) | `memory_matrix.py nets design`, `mimo_two_inputs.py design 0.6:401 1.1`, every script with `CERTDEEPC_DESIGN=1`, `sensitivity_W.py` | `redesign.json`, `single_output/w_sensitivity.json`, `w1_nets_design.json`, `two_outputs/m6_design.json` |
| Second verification of the certificates; threshold 1e-6 (appendix on tolerances) | the scripts of each certificate with `CERTDEEPC_RESULTS`, `CERTDEEPC_RESULTS_MIMO` and `CERTDEEPC_CACHE` set to empty folders (the scripts of two outputs keep partial results in the cache and reuse them), `compare_runs.py` | `second_verification.json`, `second_verification_new_W.json`, `strict_threshold.json` |
| What the law decides, nine plants, scaled gains (Sec. V; App. X), cost (App. VI) | `law_sweep.py`, `closed_loop_cost.py`, `audit_checks.py rho` | `single_output/law_sweep.json`, `cost_loop.json`, `gaps_rho.json` |
| True plant and online noise (Sec. V; App. IX and X) | `memory_matrix.py plant`, `memory_matrix.py online`, `online_noise_dpc.py`, `mimo_online.py <m>` | `single_output/w1_plant.json`, `w1_online.json`, `online_noise.json`, `two_outputs/m7_online_m*.json` |
| Comparison of formulations with exact data | `comparison_zcx_mpc.py zcx` (margin set by `CERTDEEPC_MARGIN_ZCX`, default 1e-7), `comparison_zcx_mpc.py pwq` | `single_output/comparison_zcx_m1e-07.json`, `comparison_pwq.json` |
| Least-squares MPC, timings | `comparison_zcx_mpc.py mpc`, `timing.py` | `single_output/comparison_mpc.json`, `cost.json` |
| Complete explicit laws: closure by adjacency, facets paired and sum of volumes (Sec. IV-D; App. I) | `complete_laws.py`, `complete_laws.py fresh`, `coverage_checks.py laws`, `coverage_checks.py networks` | `single_output/laws_coverage.json`, `laws_fresh.json`, `coverage_laws.json`, `coverage_networks.json` |
| Choice of the window length T from a bound of the lag (Sec. III; App. V) | `lag_selection.py` | `single_output/lag_selection.json` |
| Window shorter than the lag (Sec. III; App. V) | `lag_too_short.py`, `lag_too_short.py two_outputs` | `single_output/lag_too_short.json`, `lag_too_short_two_outputs.json` |
| Certificates at the ceilings of Table I, order 2, with their W | `ceiling_matrices.py` | `single_output/ceiling_matrices.json` |
| Process disturbance (Prop. 1, Sec. V; App. VII) | `process_disturbance.py` | `single_output/process_disturbance.json` |
| Synthesized quadratic and piecewise-quadratic Lyapunov functions (Sec. V; App. VIII) | `pwq_baseline.py order2`, `order3`, `ceiling3`; `maximum` and `pwq_exact_maximum.py` (two outputs and quadruple tank) check the certificates by an exact maximization over the outputs, the second one also with a local search between the sampled windows | `single_output/pwq_order2.json`, `pwq_order3.json`, `pwq_ceiling3.json`, `pwq_maximum.json`, `pwq_exact_maximum_two_outputs.json` |
| Cost of the two Lyapunov candidates, U and synthesized (Sec. V; App. VIII) | `candidate_costs.py <order2\|order3\|two_outputs_1\|two_outputs_2> <U\|pwq> [limit in s]` (`two_outputs_2 pwq 1800` for the paper) | `single_output/candidate_costs_*.json` |
| Evaluation of the laws, affine pieces of the DeePC law (Table II; App. II) | `evaluation_times.py` | `single_output/evaluation_times.json` |
| Amount of data and more realizations (App. III) | `data_and_realizations.py amount`, `realizations` | `single_output/data_amount.json`, `realizations_area.json`, `vertices_ceiling2_full_s40{6..10}.json` |
| Certified fraction against noise (App. III) | `data_and_realizations.py curve2`, `curve3`, `fig_curves.py` | `single_output/curve_order2.json`, `curve_order3.json`, `figures/curves.pdf` |
| Figure of the certified sets | `fig_sets.py` | `figures/certified_sets.pdf` |

The overview figure of the extended version is a diagram and has no data. Appendices are those of the extended version.

## Tests

```
pytest tests
```

The smoke test builds the explicit DeePC law of order 2 from exact data, certifies it on the whole domain and compares the result with `results/single_output/nominal.json` (under a minute). `test_coverage.py` checks that the coverage test accepts a partition of a box and finds a missing region and a gap of width 1e-5. `test_forms.py` checks the forms of V in the thin regions of a stored law.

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

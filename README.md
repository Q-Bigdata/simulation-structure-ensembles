# Structural uncertainty in stochastic simulation

This repository contains the analysis software for *Language-Model Ensembles as a Probe of Structural Uncertainty in Stochastic Simulation*. It measures disagreement for a specified mixture of generators, prompts and acceptance rules. The coverage experiments condition on fixed ensembles and fitted response surfaces.

## Data sources and availability

Use the extracted folder `submission_package/7_replication_package` from the accompanying research supplement. The study uses synthetic systems. The supplement supplies designs and run plans in `specs`, recorded coding decisions in `audit`, generated source files as experimental observations, reference outputs, archived simulation records, truth pools and coverage records in `outputs`. The software alone cannot reconstruct those inputs. No model API call or third-party empirical dataset is needed.

Check that the two original run plans match the following SHA-256 values before using the supplement.

| File | SHA-256 |
| --- | --- |
| specs/run_plan.csv | b0daba5d16e736848ea7a1c1b6b4973289b53fa9953d49f26d635c31a01c301b |
| specs/run_plan_isolated.csv | 1b8dbc6758c8ae958a9e76f3b07e18ae90ad07b430c7f50338e91bae7c794c70 |

During review the experiment data travel with the manuscript. The authors plan to archive the research data separately in a public data repository after acceptance. The MIT license applies to the software supplied here. It does not grant rights to the separate experimental inputs.

## Run

Use a clean Python 3.13.5 environment with the dependencies in `requirements.txt`. From this directory, run each command with a fresh destination outside the extracted input folder. Adjust the relative paths to match the extraction location.

```sh
python -m pip install -r requirements.txt
python -I -B reproduce.py render ../submission_package/7_replication_package ../rendered
python -I -B reproduce.py plan ../submission_package/7_replication_package ../planned
python -I -B reproduce.py audit ../submission_package/7_replication_package ../audited
python -I -B reproduce.py analysis ../submission_package/7_replication_package ../analysis
```

* `render` reads archived summaries and exports 18 LaTeX table fragments and five plots (including the pooled best-fit comparator in Figure 3 and full sample-size coverage in Table EC.7). The design table and the sensitivity tables EC.13--EC.14 in the manuscript are typeset directly in LaTeX.
* `plan` checks file presence and enumerates 1,004 planned records across independent and shared seeds. It does not execute the generated programs.
* `audit` rebuilds coding summaries, fingerprint classes, variance estimates, attribution and diagnostics using the saved simulations. It aggregates the archived coverage records.
* `analysis` also recomputes the ten coverage studies. The full setting uses 1,000 repetitions per study. For a smoke test use `--reps 10` with a separate destination. Small runs do not reproduce the paper estimates.
* `simulate` runs the supplied programs and reference simulators before analysis. Inspect the external generated source and use a disposable offline environment with resource limits and no credentials. Python isolated mode alone is insufficient for untrusted code. This mode can take substantial time and disk space. It still uses the generation records, audit labels, design metadata and historical comparison summaries from the supplement.

```sh
python -I -B reproduce.py simulate ../submission_package/7_replication_package ../simulated
```

## Interpretation and checks

Inspect `outputs/tables`, `figures` and `settings.json` under the destination for each completed analysis or rendering. Retain the exact input version and environment when comparing results. The scripts set simulation and analysis seeds internally. Linear algebra and random draws may differ across platforms. Study labels A through D identify the bank, clinic, oven and inventory systems.

Offline commands `render`, `plan`, `audit`, and `analysis` (including `--check full` across all 10 scenarios at 1,000 repetitions) have been verified against the archived supplement; `simulate` is supplied for independent end-to-end re-execution from the generated programs and has not been validated end to end here.

The archived diagnostic uses the covariance of the predicted means plus the diagonal of the mean conditional noise covariance divided by sample size. In analysis or simulation mode, `--check full` includes the conditional cross covariance in this diagnostic (reported across all 10 scenarios at 1,000 repetitions in Table EC.13 of the e-companion) and is recommended when outputs are correlated. Both settings use the correlation in the likelihood. Compare flag rates and the number of unflagged samples before comparing conditional coverage. Historical comparisons in EC.12 use the supplied earlier summaries. The random-program coverage is an average over programs in each repetition, so the rebuilt summary omits binomial Wilson bounds for these fractional outcomes.

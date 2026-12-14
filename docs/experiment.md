# Experiment record

## Scope and changes

The input archive contained a previous solution, including a simulator, an actor–critic model, data, existing schedules and a report. We preserved the public benchmark, data and deadlines. We reused the event engine, the peer and child calculations, adaptation function, analysis utilities and document layouts. The current solution replaces the previous imitation and actor–critic updates with symmetric parameter-based exploration. It adds residual-capacity and slack interactions, exposed delay, a drain-phase price term, a next-completion forecast, full double-precision audits, a crossed seed panel and an independent physical feasibility calculation. All reported policies and schedules were regenerated.

The [article](https://doi.org/10.1016/j.future.2026.108881) uses candidate control before Q scoring. This assignment requires full coverage. Its Table 9 units are 10^5 seconds, 10^8 joules, 10^6 cents and 10^6 seconds. Table 10 units are seconds, 10^6 joules, 10^3 cents and 10^3 seconds. We checked these scales against the [author manuscript](https://orbilu.uni.lu/handle/10993/69661). Synthetic SD cells are blank because Table 9 reports means. Printed zero SD is rounded.

## Development and budgets

The previous archive exposed group results. We ran two passes on generated chain and join fixtures, each with four trained variants at 20 episodes and two zero-training controls per fixture. See [final fixture evidence](../research/development_evidence.csv). One exploratory pass on the first synthetic DAG of each group and the three scientific topologies used seed 42 with 20 episodes and a prior control. This exposed small cost losses. We increased the return coefficients on log cost and log tardiness from 3 and 0.045 to 6 and 0.065, included a price feature near exhaustion of work and added the next-finish signal. We froze the final configuration before the complete sweep. Pilot overlap makes this a per-instance exploratory study. There was no held-out test or extra budget used to select the best seed.

- The main batch ran 270 final policies. Four trained variants × 45 runs × 20 episodes used 3,000,000 training decisions. Ten policy-gradient updates per fit used two episodes each. Two controls had no updates. The primary method alone used 750,000 training decisions and 450 updates. See [per-run records](../submission/per_run.csv), [environment](../submission/run_environment.json) and [elapsed time](../submission/batch_timing.json). The eight-worker sweep took about 45.4 s after coordinator warm-up. Worker startup and cache loading can affect timings.
- Synthetic repeat k uses 42 + 1000(k−1). The scientific seeds are 42, 1042, 2042, 3042 and 4042. The [additional panel](../submission/sensitivity/per_run.csv) uses the same five seeds on every input. Its 135 new fits used 2,100,000 training decisions and 1,350 updates, taking about 33.1 s with six workers. Validation and reproduction are separate from optimization. Training and evaluation use the given instances and fixed deadlines.
- The model uses 112 float64 coefficients, 896 bytes before packaging. The 45 main evaluations used 37,500 decisions and scored 2,349,105 pairs. Each final policy had one full public-environment pass. Offline forecast probes also advanced the base state through the sampled prefix, used 405 forks and 5,130 hypothetical assignments. Training and inference used zero forks. Diagnostics, official replay and compilation are separate from actor latency. No GPU is required.
- The full run and five controls used identical input pairs. The four learned variants have the same perturbation stream per seed. The prior control and random control act without learning. Temperature, gradient-based online tuning and post-processing play no role at evaluation.

## Audit schema

For each primary run see `submission/runs/full/<stem>__seed<seed>/`. The logged training return is a dimensionless internal reward. Each plus/minus pair reports one update on its second row. The checkpoint flag identifies the highest training return after the first pair. The frozen policy contains only coefficients and workflow, variant and seed identifiers.

For decision k starting at zero, slice the arrays in all_scores.npz by offsets[k] through offsets[k+1] exclusive. Index pair_index into tasks and vms. Every row receives a score and the all-true physical_mask marks the valid pairs in the supplied environment order. The selected_row in decisions.csv is relative to that slice. The decision_order column starts at one. Forecast columns are named in forecast_fields. Exposed wait combines peer tardiness and unabsorbed placement delay. Next finish refers to currently committed reservations after the action, before any subsequent placements.

The fork study uses the 15%, 45% and 75% decision indices. It compares a selected and an alternative placement with an earliest-finish continuation and an untreated copy. The estimates cover only observed peers or complete child panels within the 12-step window. Reported queue-related error is conditional on this selection. See [raw diagnostics](../submission/forecast_diagnostics.csv).

## Statistics and limits

The scientific workflows are three fixed topologies. Their five-seed summaries use sample SD. Each matched synthetic comparison uses one row per DAG. Percent improvements omit near-zero denominators. Two-sided Wilcoxon tests and rank-biserial effects use raw paired differences. Percentile intervals resample paired rows 20,000 times with seed 20261125. Holm correction covers four metrics separately within each control comparison. A significant improvement requires adjusted p below 0.05 and a positive lower bound on mean raw benefit.

For a provenanced set of 45 DAQ-TORL schedules, run the following in a fresh reproduction after batch validation.

    python -m research.analyze --runs reproduced --daq-schedules path/to/official_schedules

The code checks file names and replays all actions. The operator must establish that the schedules really came from the reference method. Until then, only the published group comparison applies. The [capacity certificate](../research/bounds.py) uses printed targets and continuous busy-time variables. It relaxes precedence and communication constraints. Its mixture weights certify a lower bound and have no influence on the policy.


## Extended experiments

The exploratory cost-floor package and the reward-timing study are documented in [extended_experiments.md](extended_experiments.md). They leave every primary result in this record unchanged.

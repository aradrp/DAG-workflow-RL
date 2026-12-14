# Reservation-aware reinforcement learning for DAG workflows

[راهنمای فارسی](START_HERE_FA.md) · [Research manuscript](docs/research_manuscript.pdf) · [Assignment](docs/course_assignment.pdf)

A four-head actor scores every ready task paired with every free VM. It combines successor availability, the delay a reservation imposes on competing tasks, and the part of its own placement delay that exceeds the available slack. A parameter-space reinforcement learning update trains a separate policy per workflow and seed. The frozen actor makes the final joint decision.

## Results

The official evaluator accepted all 45 primary schedules. Positive values below are percentage reductions against the published DAQ-TORL means in [Tables 9 and 10](https://orbilu.uni.lu/handle/10993/69661). Each synthetic group averages ten different DAGs. Each scientific group averages five training seeds on one topology.

| Group | Makespan | Energy | Cost | Tardiness |
|---|---:|---:|---:|---:|
| S1 | 2.218% | 1.564% | 0.157% | 71.328% |
| S2 | 2.417% | 1.678% | −0.210% | 69.027% |
| S3 | 1.091% | 0.783% | 0.036% | 80.069% |
| CyberShake | 3.966% | 2.810% | −0.381% | 99.978% |
| Inspiral | 0.411% | 0.282% | 0.003% | 99.980% |
| Montage | 9.863% | 7.378% | −1.389% | 97.427% |

**21 of 24** group means improved. **8 of 24** cleared the strict 5% margin. The course clarification permits treating printed means as fixed numerical targets. The [capacity calculation](submission/joint_bounds.csv) shows why the simultaneous margin is infeasible for each group under these references. Close results depend on printed precision. No individual DAQ-TORL runs were available for paired tests.

In a separate [five-seed panel](submission/sensitivity/stability.csv), seed 42 improved 20 cells and 18 improved under all five seeds. Every group cleared the 5% tardiness margin under every seed. The panel adds 135 schedules to 30 common primary runs. The 45 required submission files remain isolated.

![Four physical outcomes](submission/figures/published_comparison.png)

### Extended experiments

Two exploratory studies were added after the primary study was frozen. Details, disclosures and commands are in [docs/extended_experiments.md](docs/extended_experiments.md).

- **Cost floor, 30 episodes per run.** Ten extra episodes after the 20-episode training add one actor input, the surplus-capacity price, and keep the cheapest episode within a makespan and energy tolerance. The [combined package](submission/extended_cost_floor) improves **all 24 cells**. The tolerance is 3% for five groups and 11% for Montage. It was chosen per group after seeing results. All 45 schedules validate.

| Group | Makespan | Energy | Cost | Tardiness |
|---|---:|---:|---:|---:|
| S1 | 1.510% | 1.028% | 0.208% | 66.295% |
| S2 | 1.084% | 0.720% | 0.038% | 52.317% |
| S3 | 0.491% | 0.367% | 0.091% | 78.609% |
| CyberShake | 1.749% | 1.223% | 0.237% | 69.800% |
| Inspiral | 0.069% | 0.044% | 0.046% | 99.980% |
| Montage | 0.100% | 0.164% | 0.324% | 97.912% |

- **Stability, ablations and fresh DAGs.** Under five seeds the package beats the printed mean in 19 of 24 cells every time. S2 cost and Inspiral are the unstable cells. Retrained ablations show that the extra cost-floor episodes cause the cost gain. The new input is what fixes Montage. On 12 freshly generated DAGs, fixed in advance, the rule lowers cost by 0.41% (Holm p = 0.008).
- **Reward timing.** Charging a task's full lateness when it is assigned versus charging lateness as it accrues per interval made no significant difference on 30 matched DAGs at γ = 0.995 or 0.999 (all Holm p ≥ 0.99). See [submission/reward_timing](submission/reward_timing).

## Reproduce

Tested on Windows 11, Python 3.12.2, Intel Core i9-13950HX, CPU only. The full check below, including `research.reproduce`, was repeated on Linux with Python 3.12.3 and 4 cores: all 405 schedules, 45 retrained actors and their scores matched exactly. Use Python 3.12. NumPy 1.26.4 has no wheel for 3.13. Use a fresh environment. In PowerShell, from this directory:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    $env:OPENBLAS_NUM_THREADS = "1"
    $env:OMP_NUM_THREADS = "1"

On Linux or macOS:

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
 If PowerShell blocks activation, substitute `.\.venv\Scripts\python` for `python`. Initial compilation can take longer than inference.

### Check the supplied evidence

    python -m unittest discover -s tests -v
    python -m benchmark.batch_validate --schedules submission/schedules --output replayed_metrics.csv
    python -m research.verify --runs submission
    python -m research.reproduce --runs submission --workers 6

The last command independently replays 405 schedules, matches each to its saved actor, retrains the 45 primary actors, and checks their full scores, forecasts, and decisions. The supplied [simulator protocol](BENCHMARK_PROTOCOL.md) defines times, deadlines and physical units. Inputs and the public simulator are unchanged.

### Recreate one schedule

    python -m scheduler.run infer --instance data/CyberShake_1000.json --deadlines deadlines/CyberShake_1000.csv --policy submission/runs/full/CyberShake_1000__seed42/policy.npz --schedule demo_replay/CyberShake_1000__seed42.csv --audit demo_replay/audit
    python -m benchmark.replay data/CyberShake_1000.json deadlines/CyberShake_1000.csv demo_replay/CyberShake_1000__seed42.csv

### Train from scratch

Use a new output directory each time. The supplementary steps precede manuscript generation because its tables use their results.

    python -m scheduler.run experiment --dev --episodes 20 --workers 2 --output dev_reproduction
    python -m scheduler.run experiment --episodes 20 --workers 8 --output reproduced
    python -m benchmark.batch_validate --schedules reproduced/schedules --output reproduced/validated_metrics.csv
    python -m research.analyze --runs reproduced
    python -m research.bounds --runs reproduced
    python -m research.stability --runs reproduced --workers 6
    python -m research.reproduce --runs reproduced --workers 6
    python -m research.figures --runs reproduced
    python -m research.manuscript --runs reproduced --output reproduced/manuscript.pdf

For the extended experiments see the commands in [docs/extended_experiments.md](docs/extended_experiments.md).

The manuscript generator is for this frozen study. Recheck narrative claims after changing the method.

## What to inspect

- [Protocol and budget](docs/experiment.md) documents the pilot, per-run training, reference handling, statistical units and files.
- [Official results](submission/validated_metrics.csv) give makespan in seconds, joules, cents and total task tardiness in seconds. [Group summaries](submission/group_metrics.csv) include SD, median and extrema for six variants.
- [Published comparisons](submission/published_daq_torl_comparison.csv), [paired controls](submission/synthetic_paired_statistics.csv), [seed-level results](submission/sensitivity/group_by_seed.csv) and [forecast errors](submission/forecast_summary.csv) answer distinct questions.
- [Training code](scheduler/run.py), [actor and forecasts](scheduler/policy.py), [event engine](scheduler/engine.py) and [diagnostic forks](scheduler/calibration.py) implement the experiments.
- [Defense guide (Persian)](docs/defense/DEFENSE_GUIDE_FA.md) and [slides](docs/defense/defense_slides.pdf), rebuilt from the result files by `python docs/defense/build_slides.py`.

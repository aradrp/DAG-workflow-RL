<div align="center">

# Reservation-aware reinforcement learning for DAG workflows

**A small learned scheduler that decides which task runs next, and on which fog or cloud VM.**

![Python 3.12](https://img.shields.io/badge/python-3.12-257de0)
![CPU only](https://img.shields.io/badge/hardware-CPU%20only-55677b)
![Cells better](https://img.shields.io/badge/beats%20published%20mean-24%2F24%20cells-007771)
![Schedules validated](https://img.shields.io/badge/schedules%20validated-45%2F45-007771)

[راهنمای فارسی](START_HERE_FA.md) · [Manuscript](docs/research_manuscript.pdf) · [Slides](docs/defense/defense_slides.pdf) · [Assignment](docs/course_assignment.pdf)

[Results](#results) · [How it works](#how-it-works) · [Limits](#limits) · [Reproduce](#reproduce) · [Repository map](#repository-map)

</div>

---

A workflow is a graph of tasks in which some tasks must wait for others. Whenever a task is ready and a VM is free, the scheduler picks one (task, VM) pair. Giving a fast VM to one task can delay another that needs it more, so this actor forecasts that delay before it commits. It is trained per workflow, has 112 coefficients, and is measured on makespan, energy, cost and total tardiness.

## Results

![Both packages against the published means](submission/extended_cost_floor/figures/published_comparison.png)

Gains are the percent by which our group mean is **lower** than the DAQ-TORL mean printed in [Tables 9 and 10](https://orbilu.uni.lu/handle/10993/69661). S1 to S3 average ten synthetic DAGs each. CyberShake, Inspiral and Montage average five seeds on one topology each. All schedules pass the unchanged course evaluator.

| | Primary study | Cost-floor package |
|---|---|---|
| Cells better than the published mean | 21 of 24 | **24 of 24** |
| Training episodes per run | 20, as in the paper | 30 |
| Status | Confirmatory, frozen | Exploratory, tolerance chosen after seeing results |
| Cells better under all five seeds | 18 of 24 | 19 of 24 |
| Files | [schedules](submission/schedules) · [metrics](submission/validated_metrics.csv) · [comparison](submission/published_daq_torl_comparison.csv) | [schedules](submission/extended_cost_floor/schedules) · [metrics](submission/extended_cost_floor/validated_metrics.csv) · [comparison](submission/extended_cost_floor/published_comparison.csv) |

<details>
<summary><b>Exact numbers for both packages</b></summary>

**Cost-floor package**

| Group | Makespan | Energy | Cost | Tardiness |
|---|---:|---:|---:|---:|
| S1 | +1.510% | +1.028% | +0.208% | +66.295% |
| S2 | +1.084% | +0.720% | +0.038% | +52.317% |
| S3 | +0.491% | +0.367% | +0.091% | +78.609% |
| CyberShake | +1.749% | +1.223% | +0.237% | +69.800% |
| Inspiral | +0.069% | +0.044% | +0.046% | +99.980% |
| Montage | +0.100% | +0.164% | +0.324% | +97.912% |

**Primary study**

| Group | Makespan | Energy | Cost | Tardiness |
|---|---:|---:|---:|---:|
| S1 | +2.218% | +1.564% | +0.157% | +71.328% |
| S2 | +2.417% | +1.678% | **−0.210%** | +69.027% |
| S3 | +1.091% | +0.783% | +0.036% | +80.069% |
| CyberShake | +3.966% | +2.810% | **−0.381%** | +99.978% |
| Inspiral | +0.411% | +0.282% | +0.003% | +99.980% |
| Montage | +9.863% | +7.378% | **−1.389%** | +97.427% |

Eight primary cells clear the strict 5% margin: all six tardiness cells, plus Montage makespan and energy.

</details>

### When should lateness be charged?

One experiment compares charging a task's full lateness when it is assigned with charging it gradually while the task stays unfinished past its deadline. On 30 matched DAGs, **neither timing was significantly better** on any of the four outcomes (γ = 0.995 and 0.999, all Holm p ≥ 0.99). This learner optimizes a whole-episode return, so timing can only act through the discount γ. See [the study](docs/extended_experiments.md#2-reward-timing-lateness-at-assignment-versus-per-interval) and [its data](submission/reward_timing).

### What each part contributes

![Tardiness of the full actor against five controls](submission/figures/tardiness_ablation.png)

Removing the forecasts or the reservation signal raises tardiness significantly. Adaptive weights did not beat fixed weights.

## How it works

```mermaid
flowchart LR
    A["Event<br/>ready tasks × free VMs"] --> B["28 features per pair<br/>time, energy, price, slack"]
    A --> C["Forecasts per pair<br/>children released,<br/>rival tasks delayed"]
    A --> D["State and recent outcomes"]
    C --> B
    D --> E["Four weights w(t)<br/>makespan, energy,<br/>cost, tardiness"]
    B --> F["Score = Σ w · θ · features"]
    E --> F
    F --> G["Run the best pair<br/>advance the clock"]
    G --> A
```

1. **Score everything.** Every ready task is paired with every free VM. No pair is filtered out, and the highest score is executed.
2. **Look ahead.** For each pair, the actor estimates when child tasks become ready and how much later rival tasks would finish if this VM were taken.
3. **Adapt.** The four objective weights move with the state of the run and the outcomes seen so far.
4. **Learn.** Training perturbs all coefficients in two opposite directions, runs one full episode each way, and steps toward the better one. Ten such updates make 20 episodes. The best training episode is frozen.
5. **Cut cost (cost-floor package only).** Ten more episodes test a 29th feature that decides which expensive VM stays idle when VMs outnumber ready tasks. The cheapest episode within a makespan and energy tolerance is kept.

<details>
<summary><b>See the weights and coverage during two runs</b></summary>

![Objective weights and scored pairs](submission/figures/weights_and_coverage.png)

</details>

## Limits

- **Tardiness gains need context.** The supplied deadlines are a greedy earliest-finish schedule plus 10%. That greedy rule alone therefore reaches zero tardiness on all 33 inputs, which our actor does not. In exchange, it misses the published cost in five of six groups. Our primary actor beats it on makespan and energy in all six groups and on cost in four ([data](submission/greedy_reference.csv)).
- **The 24/24 result is exploratory.** The tolerance is 3% for five groups and 11% for Montage, picked after seeing results. With 3% everywhere, 23 of 24 cells improve. On 12 fresh DAGs the same rule cut cost by 0.41% against the primary actor (Holm p = 0.008) and raised makespan by 1.40%.
- **Some margins are thin.** S2 cost and the Inspiral cells change sign between seeds.
- **No paired test against DAQ-TORL.** Only its group means are published.
- **Training is per workflow.** This is not evidence of zero-shot generalization.

![Each seed against the published mean](submission/extended_cost_floor/figures/seed_stability.png)

Small gains are partly physical. Even a relaxed model that ignores precedence and transfers cannot improve makespan, energy and cost by 5% at once in any group. The [ceiling](submission/joint_bounds.csv) ranges from 0.28% for Inspiral to 4.00% for Montage.

![Makespan against its physical lower bound](submission/figures/makespan_lower_bound.png)

## Reproduce

Use Python 3.12 in a fresh environment (NumPy 1.26.4 has no wheel for 3.13).

**Linux or macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
```

If PowerShell blocks activation, use `.\.venv\Scripts\python` instead of `python`.

### Check the supplied evidence

```bash
python -m unittest discover -s tests -v
python -m benchmark.batch_validate --schedules submission/schedules --output replayed_metrics.csv
python -m research.verify --runs submission
python -m research.reproduce --runs submission --workers 4
python -m research.extended --reproduce submission/extended_cost_floor
```

`research.reproduce` replays 405 schedules, retrains the 45 primary actors and compares every score, forecast and decision. It takes about a minute on four cores. Results matched exactly on Windows 11 (Python 3.12.2) and Linux (Python 3.12.3).

<details>
<summary><b>Recreate one schedule</b></summary>

```bash
python -m scheduler.run infer --instance data/CyberShake_1000.json --deadlines deadlines/CyberShake_1000.csv --policy submission/runs/full/CyberShake_1000__seed42/policy.npz --schedule demo_replay/CyberShake_1000__seed42.csv --audit demo_replay/audit
python -m benchmark.replay data/CyberShake_1000.json deadlines/CyberShake_1000.csv demo_replay/CyberShake_1000__seed42.csv
```

</details>

<details>
<summary><b>Train everything from scratch</b></summary>

Use a new output directory each time.

```bash
python -m scheduler.run experiment --dev --episodes 20 --workers 2 --output dev_reproduction
python -m scheduler.run experiment --episodes 20 --workers 8 --output reproduced
python -m benchmark.batch_validate --schedules reproduced/schedules --output reproduced/validated_metrics.csv
python -m research.analyze --runs reproduced
python -m research.bounds --runs reproduced
python -m research.stability --runs reproduced --workers 6
python -m research.reproduce --runs reproduced --workers 6
python -m research.figures --runs reproduced
python -m research.manuscript --runs reproduced --output reproduced/manuscript.pdf
```

The manuscript text belongs to this frozen study. Recheck its claims after changing the method. Commands for the cost-floor, ablation, fresh-DAG and reward-timing studies are in [docs/extended_experiments.md](docs/extended_experiments.md).

</details>

<details>
<summary><b>Redraw the figures</b></summary>

```bash
python -m research.figures --runs submission
python -m research.extended_figures --package submission/extended_cost_floor
python -m research.greedy_reference --output submission/greedy_reference.csv
```

</details>

## Repository map

| Path | What is inside |
|---|---|
| [`scheduler/policy.py`](scheduler/policy.py) | Features, forecasts, adaptive weights and pair scores |
| [`scheduler/engine.py`](scheduler/engine.py) | Compiled event simulator that runs one episode |
| [`scheduler/run.py`](scheduler/run.py) | Training, cost-floor stage, inference and export |
| [`scheduler/workflow.py`](scheduler/workflow.py), [`calibration.py`](scheduler/calibration.py) | Input arrays, development DAGs, offline forecast checks |
| [`benchmark/`](benchmark) | Course simulator and evaluator, unchanged ([protocol](BENCHMARK_PROTOCOL.md)) |
| [`research/`](research) | Statistics, bounds, ablations, verification, figures, manuscript |
| [`data/`](data), [`deadlines/`](deadlines) | 33 supplied workflows and due dates, unchanged |
| [`submission/`](submission) | Schedules, trained actors, decision traces and result tables |
| [`docs/`](docs) | [Experiment record](docs/experiment.md), [extended studies](docs/extended_experiments.md), manuscript, [defense guide in Persian](docs/defense/DEFENSE_GUIDE_FA.md) |
| [`tests/`](tests) | 15 tests for the simulator, actor, ablations and reward timing |

Based on S. Momenzadeh and N. Khaledian, [DAQ-TORL](https://doi.org/10.1016/j.future.2026.108881), *Future Generation Computer Systems* 189, 108881.

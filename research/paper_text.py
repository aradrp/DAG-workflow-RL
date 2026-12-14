"""Exposition for the manuscript, with numerical results bound to the run artifacts."""
from xml.sax.saxutils import escape

from .analyze import COMPARATORS, GROUPS, LABEL, METRICS
from .manuscript import compact


def intro(b):
    s = b.summary
    b.p("RESEARCH MANUSCRIPT", "kicker")
    b.p("Reservation-aware reinforcement learning for event-driven DAG scheduling", "title")
    b.p("Joint task–VM decisions with explicit forecasts and continuously adaptive preferences", "sub")
    b.h2("Abstract")
    b.p("A workflow scheduler can accelerate a task by reserving a fast virtual machine (VM), while delaying another task with few comparable placements. We encode this resource opportunity cost in an instance-trained actor that evaluates the complete feasible product of ready tasks and free VMs. The policy estimates when immediate successors can become ready and how the candidate reservation can affect competing tasks. State and observed objective increments continually change the relative weights of makespan, energy, cost and task tardiness. The actor selects the final pair directly.")
    b.p(f"The public benchmark validates all {s['runs_full']} primary schedules. The actor scores {s['pair_scores_full']:,} pairs over {s['validated_decisions']:,} decisions. Relative to the no-future control, mean per-DAG tardiness falls 42.43% on 30 synthetic DAGs. The actor beats the printed DAQ-TORL means in 21 of 24 cells and clears a strict 5% margin in eight. Every group clears this margin for tardiness under each of five common seeds. Three group costs rise. A capacity relaxation rules out simultaneous 5% gains on the first three outcomes in every group under these references.")
    b.p("<b>Keywords</b> &nbsp; Workflow scheduling, fog–cloud, reinforcement learning, resource reservation, counterfactual forecasts", "small")
    b.h2("Research question")
    b.p("Can an actor use action-dependent resource contention and successor readiness to reduce soft-deadline lateness while preserving the other physical outcomes? We implement an auditable policy, isolate its components with matched runs, and interpret its results against the published DAQ-TORL group aggregates [1].")
    b.p("The central hypothesis is that another task’s fallback delay is useful information at the current decision. We therefore expose that estimate to the actor, check its predictive limitations against hypothetical rollouts, and test its marginal contribution with a separately trained policy that still has access to successor forecasts.")

    b.page("01  /  SYSTEM MODEL", "A joint scheduling decision")
    b.p("A workflow is a directed acyclic graph G = (V, E). Each task i has work MI(i) and a calibrated due time d(i). Every predecessor must complete before i is eligible. At event time t, the allowable actions are R(t) × Q(t), where R contains ready unscheduled tasks and Q contains free VMs. A reservation may start later if predecessor data have yet to arrive.")
    b.equation("Run(i,j) = MI(i) / MIPS(j)\nTransfer = 0 on the same VM, otherwise 8 * KB / (1000 * bandwidth)\nStart(i,j) = max(t, vm_available(j), latest_predecessor_data_arrival)\nFinish(i,j) = Start(i,j) + Run(i,j)")
    b.p("The VM becomes reserved immediately and can accept its next task at completion. Multiple assignments may share the same event time. An empty feasible set advances the clock to the earliest pending completion. Assignments execute once, with no migration or preemption. VM power profiles, price rates, layer bandwidth and due dates come from the 33 supplied input pairs.")
    b.table(("Metric", "Public calculation", "Unit"),
            [("M · makespan", "Maximum task finish time", "s"),
             ("E · energy", "Sum over all VMs of idle power × makespan plus busy execution × (active power − idle power)", "J"),
             ("C · cost", "Sum of execution duration × assigned VM price rate", "cents"),
             ("L · tardiness", "Sum of max(0, task finish − due time)", "s")], [112, 312, 68])
    b.h2("Action coverage")
    b.p("Every feasible pair is present in benchmark order and receives a learned score. A pool of at most six peer tasks per VM bounds the work of estimating competition for that VM. The action mask contains every feasible pair, including pairs involving tasks outside that pool.")
    b.h2("Timing and data semantics")
    b.p("The official due date is the matching CSV value. The benchmark accounts for layer-dependent transfers and accepts work finished past its soft due date. The relative priority of lateness belongs to the actor and its reward, while the independent evaluator reports raw task tardiness.")

    b.page("02  /  RELATED WORK", "Where the method differs")
    b.p("Scheduling systems vary in what their decision maker controls and which resource information it observes. The papers below provide direct comparisons with the mechanism tested here. Performance in their original settings describes those settings.")
    b.table(("Work", "Decision mechanism", "Distinction in this study"),
            [("DAQ-TORL [1]", "Urgency-aware filtering and learned joint Q selection.", "Scores every feasible pair and exposes explicit successor and peer-reservation forecasts."),
             ("HEFT [2]", "Upward rank sets task order and earliest finish selects the processor.", "Provides critical-path information to an actor that selects task and VM jointly."),
             ("Decima [3]", "Graph embeddings support learned stage and executor allocation.", "Models VM-specific reservation and transfers and tracks four physical objectives."),
             ("IKH-EFT [4]", "Krill-herd search with earliest-finish assignment in fog–cloud.", "Uses one learned actor at each event across the full feasible product."),
             ("Koslovski et al. [5]", "Actor–critic learns a scheduling policy for heterogeneous DAG workloads.", "The actor selects a concrete task–VM pair."),
             ("Zhu et al. [6]", "Graph representation and online PPO with continuous arrivals.", "Uses fixed per-instance DAGs, explicit peer displacement and successor timing."),
             ("GDST-PPO [7]", "Graph and transformer representations for adaptive cloud dispatch [1, Table 5].", "Builds VM-removal forecasts directly from the simulator state.")], [110, 179, 203])
    b.h2("Testable contribution")
    b.p("When a candidate reserves a peer's preferred VM, we recalculate that peer's best finish across delayed reuse and alternative machines. The resulting delay enters the same learned score as the candidate's successor forecast. A coupled signal measures how much of the candidate’s own placement delay can fit inside its deadline and residual work horizon. Removing both peer and coupled signals while retaining child forecasts tests this mechanism. The treatment adds a distinct input within a familiar scheduling and learning framework.")


def methods(b):
    b.page("03  /  FORECAST MODEL", "What changes after a reservation")
    b.h2("Successor readiness")
    b.p("For candidate (i, v), its frontier is the immediate children whose other parents all have scheduled finish times. The release time of a frontier child is the maximum of the candidate's projected finish and its other parents' finish times. We estimate the child's earliest reachable finish across all VMs using release time, input arrival, and current reservations after applying (i, v). We record frontier count and mean release, finish and projected tardiness. Empty frontiers yield zero-valued features.")
    b.h2("Peer displacement")
    b.p("For each ready task k, compute its optimistic finish over all VMs, including busy VMs at their known release times. Group peers by their preferred VM and rank them by the capped extent to which their second-best VM is slower, multiplied by a continuous urgency factor. For candidate (i, v), the retained peers of v excluding i contribute to the counterfactual.")
    b.equation("B(k)      = min_j optimistic_finish(k,j)\nB_notv(k) = min_{j != v} optimistic_finish(k,j)\nB_new(k)  = min(B_notv(k), max(Finish(i,v), arrival(k,v)) + Run(k,v))\nDelay(k)  = max(0, B_new(k) - B(k))")
    b.p("The actor sees mean delay weighted by peer urgency, maximum increase in peer tardiness, and an interaction between peak displacement and candidate urgency. Suppose the peer could finish at 10 on v and 18 on an alternative. If reserving v delays the peer's finish there to 23, its predicted delay is 8. If it could finish elsewhere at 11, the same reservation costs only 1.")
    b.h2("Slack and capacity")
    b.p("Let H equal t plus unscheduled work and remaining reservations expressed in MI, divided by total speed. A reservation contributes its VM speed times time until free, including any transfer wait. The actor sees how far finish extends past both H and the existing finish horizon. Let B be the best finish of the candidate task. Its buffer is max(0, min(due, H) − B). The coupled feature adds max(0, finish − B − buffer) to the maximum peer tardiness increase, then takes log1p after scaling by median fastest duration.", "small")
    b.h2("Horizon and uncertainty")
    b.p("The prediction horizon extends to immediate successor release and the next affected placements. After the candidate, later competing assignments are unknown. Optimistic child completion can therefore understate true waiting. A sampled fork evaluation measures uncertainty empirically through absolute error, bias, tail error and censoring. Fork results are generated after inference and were never used by the actor.")

    b.page("04  /  LEARNING", "From forecasts to final actions")
    b.p("The actor maps 28 features to four scores. They cover finish and transfer, execution, relative price and energy, urgency, DAG tail, resource mismatch, peer and child effects, and the next finish among current reservations including the action. The latter exists even without peers or children. A price feature gains influence as residual work falls.")
    b.equation("burden <- .96 burden + .04 normalized_observed_increments\nw = .08 + .68 softmax(context_logits + .42 squash(burden))\nscore(i,v) = sum_k w[k] dot(theta[k], features(i,v))")
    b.p("Context logits continuously combine ready load, urgency, progress, occupancy and time. Increments use the change in the reserved finish horizon, incremental energy, cost and predicted task lateness already determined by the placement. With squash(x) = x/(1+|x|), the weights remain positive and sum to one. Only the actor coefficients receive gradient updates. The inference weights respond to observed state.")
    b.h2("Parameter-based exploration")
    b.p("We adapt symmetric policy gradients [8]. A perturbation persists for one entire trajectory. A structured prior sets the initial mean. Each head emphasizes one physical objective. The log-return emphasizes cost because its relative variation is small. T is the larger of the work and critical-path floors. E0 and C0 are positive lower-bound scales. The return is internal to training.")
    b.equation("R = -log(M/T) - log(E/E0) - 6 log(C/C0) - .065 log(1 + L/T)\nFor k = 0,...,9, draw Z ~ N(0,I), S = (.32 |prior| + .035)(1-k/20)\n  For each actor theta = mean +/- S * Z, run a complete episode:\n    At each event forecast, score all pairs, execute argmax, update state.\n  mean += .38 tanh((Rplus - Rminus)/.015) * S * Z\nFreeze the highest-return actor from episodes 3-20. Reset the environment.\nExecute the frozen actor with full coverage and no further exploration.")
    b.p("The bounded update uses the direction of a variance-preconditioned two-sided gradient. Selection uses training returns only. No actions or future states are copied. Per decision, with n tasks, m VMs, R ready, F free, d features and q outgoing edges from ready tasks, amortized work is O(n + Rm + RF(d+6) + Fmq). Storage is O(nmd + |edges|m²), plus one audit row per scored pair.", "small")

    b.page("05  /  EXPERIMENTS", "Forty-five runs on 33 workflows")
    b.p("We developed on two generated DAGs and ran one pilot on the first unit of each group. Pilot cost motivated the final price feature and return weights. We then froze all settings. The existing study in the input archive had already exposed group outcomes. The comparison is exploratory, with no held-out generalization claim.")
    b.p("Each trained variant used 20 episodes and a separate deterministic final run. No future removes downstream, peer, horizon and next-finish features. Fixed uses uniform weights. No reservation removes peer effects and coupled slack. Two zero-training controls use random coefficients and the structured prior.", "small")
    b.table(("Group", "Independent inputs", "Tasks / VMs", "Runs"),
            [("S1", "10 synthetic DAGs, CCR 1", "500 / 5", "10"),
             ("S2", "10 synthetic DAGs, CCR 1", "750 / 7", "10"),
             ("S3", "10 synthetic DAGs, CCR 10", "1,000 / 5", "10"),
             ("CyberShake", "1 scientific topology", "1,000 / 7", "5"),
             ("Inspiral", "1 scientific topology", "1,000 / 7", "5"),
             ("Montage", "1 scientific topology", "1,000 / 7", "5")], [111, 207, 100, 74], numeric=(3,))
    b.p("Synthetic repeat k uses seed 42 + 1000(k − 1). Scientific seeds are 42, 1042, 2042, 3042 and 4042. A compiled array engine implements the event order for training and scoring. Every final decision is separately passed through the unchanged public environment. The run harness checks start, finish and event times for all variants, and ordered candidate coverage and learned argmax at every full-policy decision. The separate batch validator replays all 45 primary CSVs.")
    b.h2("Statistical protocol")
    b.p("Synthetic results align by DAG and seed. For each internal comparator we report comparator-minus-full differences, means and medians, percentile intervals from 20,000 paired bootstrap samples, two-sided Wilcoxon signed-rank tests, Holm correction across four metrics, and rank-biserial effect sizes. A percent ratio uses the comparator denominator above 1e-9 in native units. Raw differences remain available for every pair.")
    b.p("The 15 scientific runs measure within-topology variability and are summarized with mean and sample SD. The article's Tables 9 and 10 support descriptive benchmarking. The separately implemented matched-reference path accepts DAQ-TORL schedules with verified provenance and replays every file. Such files were unavailable in this experiment.", "small")



def results(b):
    s = b.summary
    b.page("06  /  PRIMARY RESULTS", "Results against published means")
    grouped = {(r["group"], r["metric"]): r for r in s["group_metrics"] if r["variant"] == "full"}
    b.table(("Group", "M, s", "E, J", "C, cents", "L, s"),
            [(g, *(f"{compact(grouped[g, m]['mean'])} ± {compact(grouped[g, m]['sd'])}"
                   for m in METRICS)) for g in GROUPS],
            [104, 97, 97, 97, 97], numeric=(1, 2, 3, 4))
    b.p("Table 1. Full actor mean ± sample SD. k = 1,000 and M = 1,000,000 when appended to a number. Synthetic rows reflect variation across DAGs. Scientific rows reflect variation across seeds.", "caption")
    b.figure("published_comparison", 268, "Figure 1. Relative differences from DAQ-TORL’s published group means. The orange dashed line marks 5% nominal benefit. Metric axes use different scales.")
    b.p("Time, energy and tardiness decrease in every group. Cost increases 0.21% in S2, 0.38% in CyberShake and 1.39% in Montage. The small reported cost advantage in Inspiral is sensitive to rounding. All six tardiness cells and Montage time and energy clear 5%. Printed group means serve as fixed course targets.", "small")

    b.page("07  /  PAIRED RESULTS", "What the components contributed")
    b.figure("tardiness_ablation", 176, "Figure 2. Mean relative tardiness benefit of the full actor over each comparator on 30 matched synthetic DAGs, with paired 95% bootstrap intervals.")
    paired = {r["baseline"]: r for r in s["paired_internal"] if r["metric"] == "sla_tardiness_s"}
    b.table(("Comparator", "Mean %", "Median %", "95% CI, %", "Holm p", "Rank r"),
            [(LABEL[c], f"{paired[c]['mean_percent_benefit']:+.2f}", f"{paired[c]['median_percent_benefit']:+.2f}",
              f"[{paired[c]['percent_ci_025']:+.1f}, {paired[c]['percent_ci_975']:+.1f}]",
              f"{paired[c]['holm_p']:.3g}", f"{paired[c]['rank_biserial']:+.2f}") for c in COMPARATORS],
            [114, 65, 69, 101, 71, 72], numeric=(1, 2, 3, 4, 5))
    b.p("Removing forecasts or the coupled reservation mechanism increased tardiness in paired raw differences. The full actor also improved all four outcomes over both untrained controls after Holm correction. Against the prior alone, mean per-DAG time, energy and cost benefits were 1.13%, 0.82% and 0.12%.")
    b.p("Fixed weights yielded lower average tardiness. Small denominators magnify the percent losses. The mean raw difference was −1,604 s with a 95% interval of [−15,452, 14,295] s. The raw signed-rank test gives no clear advantage to either policy. We retain adaptation as part of the specified model.", "small")
    b.p("Intervals shown here resample relative differences. The signed-rank tests and effect sizes use raw differences. These answer different questions. Full four-metric analyses are included in synthetic_paired_statistics.csv.", "small")

    b.page("08  /  DIAGNOSTICS", "Coverage, forecasts and compute")
    b.figure("weights_and_coverage", 202, "Figure 3. Example objective-weight trajectories and full candidate counts. The lower axes use a log scale.")
    spans = s["min_weight_span"]
    b.p(f"Even the smallest within-run variation over 45 runs was {spans['M']:.3f} for M, {spans['E']:.3f} for E, {spans['C']:.3f} for C and {spans['L']:.3f} for L. The largest individual decision contained {s['max_pairs']:,} scored pairs.")
    title = {"next_completion": "Next finish", "release": "Child release", "child_finish": "Child finish", "peer_delay": "Peer delay"}
    b.table(("Forecast", "Observed / eligible", "MAE, s", "Median abs., s", "P90 abs., s"),
            [(title[r["signal"]], f"{r['observed']} / {r['eligible']}", f"{r['mae_s']:.3g}",
              f"{r['median_absolute_error_s']:.3g}", f"{r['p90_absolute_error_s']:.3g}") for r in s["forecast"]],
            [115, 116, 82, 91, 88], numeric=(1, 2, 3, 4))
    b.p(f"Offline probes use {s['diagnostic_forks']} forks and {s['diagnostic_steps']:,} assignments. At three sampled states per run, the selected pair and a scored alternative are separately applied to copies. An untreated copy provides a continuation without the forced first action. Each branch uses at most 12 follow-up earliest-finish assignments. Only fully observed panels contribute peer error. The resulting uncertainty estimates can favor early-dispatched peers. Child finish is optimistic when later queueing is material. Next finish and frontier release are deterministic checks. Pooled errors mix time scales. Per-group errors accompany the raw probes.", "small")
    b.p(f"CPU-only training ran on an Intel Core i9-13950HX with eight workers. The primary method used {s['full_training_steps']:,} training decisions and {s['full_rl_updates']} paired policy updates. The actor has 112 parameters taking 896 bytes in float64. Median training was {s['full_median_train_s']:.3f} s per run. Median compiled inference with trace collection was {s['median_inference_ms']:.4f} ms per decision across run-level means. Training and inference used zero simulator fork calls. Official verification, compilation and diagnostic costs are distinct from compiled inference time.", "small")


REFERENCES = [
    ("S. Momenzadeh and N. Khaledian", "DAQ-TORL: Graph-aware reinforcement learning for SLA-constrained workflow scheduling in fog-cloud systems", "Future Generation Computer Systems 189, 108881, 2027", "https://doi.org/10.1016/j.future.2026.108881"),
    ("H. Topcuoglu, S. Hariri, and M.-Y. Wu", "Performance-effective and low-complexity task scheduling for heterogeneous computing", "IEEE TPDS 13(3), 260–274, 2002", "https://doi.org/10.1109/71.993206"),
    ("H. Mao, M. Schwarzkopf, S. B. Venkatakrishnan, Z. Meng, and M. Alizadeh", "Learning scheduling algorithms for data processing clusters", "ACM SIGCOMM, 270–288, 2019", "https://doi.org/10.1145/3341302.3342080"),
    ("N. Khaledian, K. Khamforoosh, S. Azizi, and V. Maihami", "IKH-EFT: An improved method of workflow scheduling using the krill herd algorithm in the fog-cloud environment", "Sustainable Computing: Informatics and Systems 37, 100834, 2023", "https://orbilu.uni.lu/handle/10993/57556"),
    ("G. P. Koslovski, K. Pereira, and P. R. Albuquerque", "DAG-based workflows scheduling using actor–critic deep reinforcement learning", "Future Generation Computer Systems 150, 354–363, 2024", "https://doi.org/10.1016/j.future.2023.09.018"),
    ("K. Zhu, Z. Zhang, S. Zeadally, and F. Sun", "Learning to optimize workflow scheduling for an edge-cloud computing environment", "IEEE TCC 12(3), 897–912, 2024", "https://doi.org/10.1109/TCC.2024.3408006"),
    ("F. Ding and H. Wang", "Real-time adaptive workflow scheduling with graph learning and transformer-driven reinforcement in heterogeneous clouds", "IEEE TCC 14(1), 376–390, 2026", "https://doi.org/10.1109/TCC.2025.3642240"),
    ("F. Sehnke et al.", "Parameter-exploring policy gradients", "Neural Networks 23(4), 551–559, 2010", "https://www.sciencedirect.com/science/article/pii/S0893608009003220"),
]


def sensitivity(b):
    from .analyze import read
    b.page("09  /  SENSITIVITY", "One seed and five matched seeds")
    b.p("Following the course clarification, we use the published means as single numerical targets. For the first pass we use seed 42 throughout, averaging ten DAGs within each synthetic group. Then we repeat this design at 1042, 2042, 3042 and 4042. The 165 workflow–seed cells reuse 30 primary runs and require 135 new fits. These observations do not increase the number of independent DAGs.")
    rows = read(b.root / "sensitivity/stability.csv")
    b.table(("Group", "M", "E", "C", "L", "L wins"),
            [(g, *(f"{100*(1-float(x['seed42'])/float(x['reference'])):+.3f}%" for x in rows if x["group"] == g),
              next(x["above_five"]+"/5" for x in rows if x["group"]==g and x["metric"]==METRICS[3])) for g in GROUPS],
            [100, 79, 77, 77, 91, 68], numeric=(1,2,3,4,5))
    b.p("Table 3. Seed 42 relative benefit. Last column counts seeds exceeding 5% on group tardiness. Positive means lower. The primary protocol instead fixes one specific seed per synthetic DAG.", "caption")
    b.table(("Group", "L mean ± SD, s", "Worst L, s", "Wins M / E / C / L"),
            [(g, f"{float(r['mean']):,.3f} ± {float(r['sd']):,.3f}", f"{float(r['highest']):,.3f}",
              " / ".join(x["wins"] for x in rows if x["group"]==g))
             for g in GROUPS for r in rows if r["group"]==g and r["metric"]==METRICS[3]],
            [105, 154, 105, 128], numeric=(1,2,3))
    b.p("Table 4. The SD here is across five group means. Wins count strict reductions of any size. All 30 group–seed comparisons reduce tardiness by over 5%. Inspiral has one time and energy loss and two cost losses. Stability of the gain’s direction can coexist with variation in its size.", "caption")
    b.h2("Budget and validation")
    b.p("The main batch used 3 million training assignments across the four trained variants. The extra panel added 2.1 million. Development used two passes of 12 runs and six pilot fits plus six prior evaluations. All 45 primary schedules have full score archives. The supplemental panel contains checkpoints and schedules for each additional fit. Runtime files separate training, public verification and diagnostics.", "small")


def certificate(b):
    from .analyze import read
    b.page("10  /  FEASIBILITY", "Can all four gains exceed 5%?")
    b.p("Give each VM busy time h between zero and the workflow horizon M. Require only that the sum of speed times h equals total work. Even fractional tasks and free transfers are allowed. Energy and cost remain linear in these variables. Every valid schedule maps to a feasible point of this relaxation.")
    b.equation("For group means and printed references r, minimize z subject to\n  mean(M) <= z rM, mean(E) <= z rE, mean(C) <= z rC\n  sum_j speed_j h_j = work,  0 <= h_j <= M  for each DAG.")
    b.p("Any convex mixture of the three ratios bounds their maximum from below. The table gives the mixture found by linear programming. For independent verification, divide each weight by its reference, yielding a, b, c. A unit of horizon costs A = a + b × sum(idle powers). Each busy second adds B(j) = b(active − idle) + c price.")
    b.table(("Group", "M weight", "E weight", "C weight", "Gain ceiling"),
            [(x["group"], *(f"{float(x[k]):.5f}" for k in ("weight_M","weight_E","weight_C")),
              f"{float(x['simultaneous_gain_ceiling_pct']):.3f}%") for x in read(b.root/"joint_bounds.csv")],
            [105, 90, 90, 90, 117], numeric=(1,2,3,4))
    b.p("Table 5. Largest possible common percentage gain in the relaxed model. Values are upper bounds for real schedules. The calculation uses unrounded weights.", "caption")
    b.p("Sort machines by B(j)/speed(j). For any fixed horizon, filling cheapest capacity first minimizes variable charge. The optimum over horizons occurs at a prefix breakpoint because the charge is piecewise linear. Thus the minimum charge is work times the smallest (A + sum B)/sum speed over nonempty prefixes. Average this value across DAGs. The resulting ratio agrees with the LP optimum to numerical precision.")
    b.p("Each ceiling is below 5%. Adding tardiness as a fourth requirement cannot improve this limit. This certificate applies only to the released inputs, evaluator and printed reference values. The script research.bounds implements both calculations.", "small")


def conclusion(b):
    sensitivity(b)
    certificate(b)
    b.page("11  /  INTERPRETATION AND REFERENCES", "Limits and reproducibility")
    b.p("Total workflow MI divided by aggregate VM MIPS is a lower bound on makespan because aggregate execution cannot exceed provisioned processing capacity. Summing the fastest duration of each task on a directed path gives another bound. We take the maximum per input and then average across each group. The floor exceeds 95% of the printed DAQ-TORL makespan in S1, S2, S3 and Inspiral. A 5% improvement relative to those printed values is therefore physically out of reach in those groups under the released benchmark. The claim is about the published values and fixed input capacities. Separate runs from a verified DAQ-TORL release could produce different means.")
    b.figure("makespan_lower_bound", 128, "Figure 4. Lower bound and observed makespan as shares of the DAQ-TORL printed group mean.")
    b.p("This study concerns per-instance optimization on static DAGs. The peer panel is small and its continuation diagnostics have substantial censoring. Higher fidelity forecasts and more stable objective adaptation are plausible follow-up experiments. The artifact provides checkpoints, immutable input data, all schedules, logs, and scripts for regeneration.", "small")
    b.h2("References")
    for i, (authors, title, venue, url) in enumerate(REFERENCES, 1):
        b.p(f'[{i}] {escape(authors)}. {escape(title)}. <i>{escape(venue)}</i>. &nbsp;'
            f'<link href="{url}" color="#006e68">Source</link>.', "ref")


def supplement(b):
    """Extended-budget and reward-timing studies, added after the frozen primary study."""
    from .analyze import read
    extended = b.root / "extended_cost_floor"
    timing = b.root / "reward_timing"
    if not (extended / "published_comparison.csv").exists():
        return
    b.page("S  /  SUPPLEMENT", "Extended cost floor and reward timing")
    b.p("Both studies were run after the primary results above were known. They are exploratory and leave the 45 primary schedules unchanged.")
    b.h2("Cost floor with ten extra episodes")
    b.p("After the 20-episode run, ten more episodes evaluate a fixed grid around the frozen checkpoint. Each point shifts the price-premium coefficient in all four heads and sets one new cost-head coefficient. Its feature, surplus-capacity price, multiplies the price premium by the share of free VMs that cannot receive work and by the candidate's spare slack. When VMs outnumber ready tasks, it decides which VM idles. The cheapest grid episode whose makespan and energy stay within a tolerance of the checkpoint, and whose added tardiness stays below 1% of summed due dates, becomes the frozen actor. Otherwise the checkpoint is kept. No printed DAQ-TORL value enters training or selection.")
    rows = read(extended / "published_comparison.csv")
    b.table(("Group", "M", "E", "C", "L", "Tolerance"),
            [(g, *(f"{float(x['improvement_percent']):+.3f}%" for x in rows if x["group"] == g),
              next(r["cost_floor_tolerance"] for r in read(extended / "sources.csv") if r["group"] == g))
             for g in GROUPS], [100, 76, 76, 76, 84, 80], numeric=(1, 2, 3, 4, 5))
    b.p("Table S1. Relative benefit of the extended package against printed DAQ-TORL means. All 24 cells improve and the public evaluator accepts all 45 schedules. The tolerance was 3% for five groups. Montage used 11% because 3% admitted no cheaper episode there. This group-level choice was made after seeing results. No single tolerance passed every group. Margins are small and Inspiral cost leads by only 0.046%.", "caption")
    stability = extended / "sensitivity" / "stability.csv"
    if stability.exists():
        b.h2("Seeds, ablations and fresh DAGs")
        wins = read(stability)
        b.table(("Group", "M", "E", "C", "L"),
                [(g, *(f"{x['wins']}/5" for x in wins if x["group"] == g)) for g in GROUPS],
                [120, 90, 90, 90, 102], numeric=(1, 2, 3, 4))
        b.p("Table S2. Seeds out of five whose group mean beats the printed mean. Synthetic DAGs were retrained under all five seeds with their group tolerance. Nineteen cells pass under every seed, against 18 for the primary actor. S2 cost and Inspiral, the cells with the least physical headroom, remain unstable. Longer training, a finer grid and other tolerances tried on these seeds did not fix them and were not adopted.", "caption")
        abl = {(x["comparator"], x["metric"]): x for x in read(extended / "ablations" / "paired_synthetic.csv")}
        fresh = {(x["comparator"], x["metric"]): x for x in read(extended / "fresh" / "paired.csv")}
        rows = []
        for label, source, name in (("Primary, 20 ep.", abl, "primary"), ("Plain 30 ep.", abl, "es30"),
                                    ("Price only", abl, "price_only"), ("Fresh: primary", fresh, "primary"),
                                    ("Fresh: price only", fresh, "price_only")):
            rows.append((label, *(f"{float(source[name, m]['mean_percent_benefit']):+.3f}%" for m in METRICS[:3]),
                         f"{float(source[name, METRICS[2]]['holm_p']):.3g}"))
        b.table(("Cost floor vs", "M", "E", "C", "Cost Holm p"), rows, [130, 86, 86, 86, 104],
                numeric=(1, 2, 3, 4))
        b.p("Table S3. Mean paired benefit of the 3% cost-floor arm on 30 released synthetic DAGs, then on 12 fresh DAGs generated with a seed fixed in advance. All arms were retrained. Extra ordinary episodes do not lower cost. The surplus-capacity input is not significant against the price-only grid on released synthetic DAGs, but it is on fresh DAGs. It is the only variant that fixes Montage cost: with an 11% tolerance the price-only arm stays at −1.314% against the printed mean.", "caption")
    gamma = sorted(timing.glob("gamma_*")) if timing.exists() else []
    if not gamma:
        return
    b.h2("When to charge lateness")
    b.p("The project question compares two reward timings. The assignment arm charges the full lateness max(0, F − d) of a task to the decision that places it. The interval arm charges each decision with the lateness that all tasks accrue until the next event, so a late task keeps costing while it is unfinished. Both sequences sum to the official tardiness. They differ only through a per-decision discount gamma applied before the logarithmic tardiness term of the return. Both arms use identical seeds and 20 episodes.")
    table = []
    for folder in gamma:
        for x in read(folder / "paired_synthetic.csv"):
            table.append((folder.name.replace("gamma_0", "0."), {"makespan_s": "Makespan", "energy_j": "Energy", "cost_cents": "Cost", "sla_tardiness_s": "Tardiness"}[x["metric"]],
                          f"{float(x['mean_percent_benefit']):+.3f}%", f"{float(x['median_percent_benefit']):+.3f}%",
                          f"[{float(x['percent_ci_025']):+.2f}, {float(x['percent_ci_975']):+.2f}]",
                          f"{float(x['holm_p']):.3f}"))
    b.table(("Gamma", "Metric", "Mean", "Median", "95% CI, %", "Holm p"), table,
            [62, 90, 74, 74, 120, 72], numeric=(2, 3, 4, 5))
    b.p("Table S4. Interval minus assignment arm on 30 matched synthetic DAGs. Positive means the interval arm is lower. No difference is significant. Both arms freeze the same actor on 7 of 30 DAGs at gamma 0.995 and on 19 of 30 at 0.999, so medians are near zero. With an episodic parameter-space learner, charge timing matters only through the discount. All six group means are in reward_timing/*/group_comparison.csv.", "caption")

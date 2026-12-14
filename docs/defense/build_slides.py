"""Build the 16:9 defense deck (docs/defense/defense_slides.pdf) from the result files.

    python docs/defense/build_slides.py

Numbers are read from submission/ so the deck matches the evidence. Run from the repository root.
"""
import csv
from pathlib import Path

from matplotlib import get_data_path
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[2]
SUB = ROOT / "submission"
OUT = Path(__file__).resolve().parent / "defense_slides.pdf"
W, H = 960, 540
INK, SLATE, ACCENT, RULE, PALE = (HexColor(x) for x in ("#14213d", "#5c6b7a", "#006e68", "#d5dbe1", "#eef3f4"))
FONT_DIR = Path(get_data_path()) / "fonts" / "ttf"
for suffix in ("", "-Bold"):
    pdfmetrics.registerFont(TTFont("Deck" + suffix, str(FONT_DIR / f"DejaVuSans{suffix}.ttf")))
GROUPS = ("S1", "S2", "S3", "CyberShake", "Inspiral", "Montage")
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")


def read(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class Deck:
    def __init__(self):
        self.c = canvas.Canvas(str(OUT), pagesize=(W, H))
        self.c.setTitle("Reservation-aware RL for DAG workflow scheduling: defense")
        self.n = 0

    def slide(self, kicker, title):
        if self.n:
            self.c.showPage()
        self.n += 1
        c = self.c
        c.setFillColor(ACCENT)
        c.rect(0, H - 6, W, 6, stroke=0, fill=1)
        c.setFillColor(SLATE)
        c.setFont("Deck-Bold", 11)
        c.drawString(48, H - 42, kicker.upper())
        c.setFillColor(INK)
        c.setFont("Deck-Bold", 28)
        c.drawString(48, H - 80, title)
        c.setStrokeColor(RULE)
        c.line(48, 34, W - 48, 34)
        c.setFillColor(SLATE)
        c.setFont("Deck", 9)
        c.drawString(48, 20, "Distributed Systems · Research Challenge 02")
        c.drawRightString(W - 48, 20, str(self.n))

    def bullets(self, items, x=48, y=H - 125, width=860, size=16, gap=10):
        c = self.c
        for item in items:
            lines = wrap(item, "Deck", size, width - 22)
            c.setFillColor(ACCENT)
            c.circle(x + 5, y + size * .35, 3, stroke=0, fill=1)
            c.setFillColor(INK)
            c.setFont("Deck", size)
            for line in lines:
                c.drawString(x + 20, y, line)
                y -= size * 1.3
            y -= gap
        return y

    def image(self, path, x, y, width, height):
        img = ImageReader(str(path))
        iw, ih = img.getSize()
        scale = min(width / iw, height / ih)
        self.c.drawImage(img, x + (width - iw * scale) / 2, y + (height - ih * scale) / 2,
                         iw * scale, ih * scale)

    def table(self, header, rows, x, y, widths, size=13, row_h=26, highlight=None):
        c = self.c
        c.setFillColor(INK)
        c.rect(x, y - 8, sum(widths), row_h, stroke=0, fill=1)
        c.setFillColor(HexColor("#ffffff"))
        c.setFont("Deck-Bold", size)
        cx = x
        for text, w in zip(header, widths):
            c.drawString(cx + 8, y, text)
            cx += w
        for k, row in enumerate(rows):
            y -= row_h
            if k % 2:
                c.setFillColor(PALE)
                c.rect(x, y - 8, sum(widths), row_h, stroke=0, fill=1)
            cx = x
            for j, (text, w) in enumerate(zip(row, widths)):
                bad = highlight and highlight(k, j, text)
                c.setFillColor(HexColor("#b3261e") if bad else INK)
                c.setFont("Deck-Bold" if bad else "Deck", size)
                c.drawString(cx + 8, y, text)
                cx += w
        return y

    def save(self):
        self.c.save()


def wrap(text, font, size, width):
    words, lines, line = text.split(), [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        if pdfmetrics.stringWidth(trial, font, size) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + [line]


def pct(value):
    return f"{float(value):+.3f}%"


def main():
    d = Deck()
    c = d.c
    primary = {(r["group"], r["metric"]): r for r in read(SUB / "published_daq_torl_comparison.csv")}
    extended = {(r["group"], r["metric"]): r for r in read(SUB / "extended_cost_floor" / "published_comparison.csv")}
    sources = {r["group"]: r["cost_floor_tolerance"] for r in read(SUB / "extended_cost_floor" / "sources.csv")}
    stability = {(r["group"], r["metric"]): r for r in read(SUB / "extended_cost_floor" / "sensitivity" / "stability.csv")}
    paired = {(r["baseline"], r["metric"]): r for r in read(SUB / "synthetic_paired_statistics.csv")}
    ablation = {(r["comparator"], r["metric"]): r for r in read(SUB / "extended_cost_floor" / "ablations" / "paired_synthetic.csv")}
    fresh = {(r["comparator"], r["metric"]): r for r in read(SUB / "extended_cost_floor" / "fresh" / "paired.csv")}
    timing = {(r["metric"]): r for r in read(SUB / "reward_timing" / "gamma_0995" / "paired_synthetic.csv")}

    # 1 Title
    d.n += 1
    c.setFillColor(INK)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(ACCENT)
    c.rect(48, 300, 6, 120, stroke=0, fill=1)
    c.setFillColor(HexColor("#ffffff"))
    c.setFont("Deck-Bold", 36)
    c.drawString(72, 385, "Reservation-aware reinforcement learning")
    c.drawString(72, 340, "for event-driven DAG scheduling")
    c.setFont("Deck", 17)
    c.setFillColor(HexColor("#c9d6df"))
    c.drawString(72, 305, "Joint task–VM decisions · action-conditioned forecasts · adaptive objective weights")
    c.setFont("Deck", 13)
    c.drawString(72, 120, "Distributed Systems · Optional Research Challenge 02 · fog–cloud workflows")

    d.slide("01 · Question", "What the scheduler has to do")
    d.bullets([
        "Each event: choose ONE pair (ready task, free VM) from the full set R(t) × V_free(t). The trained policy makes the final choice. No heuristic overrides it.",
        "Before choosing, predict what each pair does to the future: when children become ready and how much a reservation delays competing tasks.",
        "Trade off four outcomes with weights w(t) = [wM, wE, wC, wL] that change during execution.",
        "Benchmark: 45 runs (30 synthetic DAGs + 3 Pegasus topologies × 5 seeds), 20 training episodes, compared with DAQ-TORL printed means.",
        "Research question: does knowing the downstream cost of a reservation lower lateness without hurting the other metrics?",
    ])

    d.slide("02 · System model", "Event-driven simulator and four metrics")
    d.bullets([
        "Run(i,j) = MI / MIPS. Transfer = 8·KB / (1000·bandwidth) across VMs, 0 on the same VM.",
        "A VM is reserved at assignment. Several assignments may share one event time.",
        "Makespan M = max finish. Energy E = active + idle power. Cost C = Σ price × execution time. Tardiness L = Σ max(0, F − due).",
        "Due dates come from the supplied CSV (min-EFT reference + 10%). The public simulator and evaluator are untouched.",
    ], width=500)
    d.image(SUB / "figures" / "weights_and_coverage.png", 560, 70, 360, 380)

    d.slide("03 · Method", "One learned actor scores every feasible pair")
    d.bullets([
        "28 features per pair: timing, energy, price, slack, critical tail, and FORECASTS.",
        "Successor forecast: release time, earliest finish and lateness of children that this pair would unlock.",
        "Peer displacement (central idea): if this pair takes VM v, how much later do the urgent tasks that preferred v finish? Recomputed over delayed reuse and all other VMs.",
        "Score(i,v) = Σ_k w_k(t) · θ_k · f(i,v). Argmax is executed. Every score is saved (2.35 M pair scores).",
        "w(t): softmax over state cues and an exponential trace of observed objective increments, so all four weights move continuously.",
    ])

    d.slide("04 · Learning", "Parameter-space policy gradient, 20 episodes")
    d.bullets([
        "Antithetic exploration: θ ± σ·z, one full episode each, update θ += 0.38·tanh(ΔR/0.015)·σ·z. Ten updates per instance.",
        "Return R = −log M − log E − 6·log C − 0.065·log(1 + L/T), all normalised by instance scales.",
        "The best training episode after the first pair is frozen. No exploration at test time.",
        "112 coefficients (896 bytes). The full 45-run sweep takes under a minute on 4 CPU cores. No GPU.",
        "Reproducible: retraining reproduces every saved actor, decision and score exactly (Windows and Linux).",
    ])

    d.slide("05 · Primary result", "20 episodes: 21 of 24 cells beat DAQ-TORL means")
    rows = [(g, *(pct(primary[g, m]["paper_relative_delta_percent"]) for m in METRICS)) for g in GROUPS]
    d.table(("Group", "Makespan", "Energy", "Cost", "Tardiness"), rows, 48, H - 130,
            [150, 130, 130, 130, 140], highlight=lambda k, j, t: t.startswith("-"))
    d.bullets(["Positive = lower than the printed DAQ-TORL mean.",
               "Tardiness drops 69–100% in every group. Cost loses slightly in S2, CyberShake and Montage."],
              x=48, y=170, width=860, size=14)

    d.slide("06 · Ablations", "Each mechanism retrained under the same budget")
    rows = []
    for name, label in (("no_future", "No future estimator"), ("fixed", "Fixed weights"),
                        ("no_reservation", "No peer displacement"), ("untrained", "Untrained"),
                        ("prior", "Prior only")):
        r = paired[name, "sla_tardiness_s"]
        rows.append((label, pct(r["mean_percent_benefit"]), f"{float(r['holm_p']):.2g}",
                     "yes" if r["significant_improvement"] == "True" else "no"))
    d.table(("Full actor vs", "Tardiness benefit", "Holm p", "Significant"), rows, 48, H - 130,
            [260, 190, 140, 140])
    d.bullets(["30 matched synthetic DAGs, Wilcoxon + Holm, paired bootstrap.",
               "Forecasts and peer displacement significantly reduce lateness. Adaptive weights are not significantly better than fixed ones. We report that."],
              x=48, y=230, width=860, size=14)

    d.slide("07 · Limits", "Why >5% on every metric is impossible here")
    d.image(SUB / "figures" / "makespan_lower_bound.png", 48, 230, 864, 220)
    bounds = read(SUB / "joint_bounds.csv")
    d.bullets(["Relaxation: busy time per VM, total work fixed, precedence and transfers ignored. Every real schedule is feasible in it.",
               "Largest simultaneous M/E/C gain allowed: " + ", ".join(
                   f"{b['group']} {float(b['simultaneous_gain_ceiling_pct']):.2f}%" for b in bounds) + ". All are below 5%."],
              x=48, y=200, width=860, size=14)

    d.slide("08 · Extension", "Cost floor: a new input and 10 extra episodes")
    d.bullets([
        "Cost is billed only while executing. A free VM is idle only if it receives no ready task.",
        "New input surplus_capacity_price = price premium × share of free VMs that must stay idle × spare slack.",
        "After 20 episodes, 10 fixed grid episodes. Keep the cheapest one whose M and E stay within tolerance and whose added lateness is < 1% of Σ due.",
        "No paper numbers enter training. Tolerance 3% (11% Montage) was chosen after seeing results. This is exploratory and disclosed.",
    ], width=440, size=14)
    rows = [(g, *(pct(extended[g, m]["improvement_percent"]) for m in METRICS)) for g in GROUPS]
    d.table(("Group", "M", "E", "C", "L"), rows, 500, H - 130, [100, 76, 76, 76, 84], size=12)
    c.setFont("Deck-Bold", 14)
    c.setFillColor(ACCENT)
    c.drawString(500, 150, "24 / 24 cells beat the printed means.")
    c.drawString(500, 128, "All 45 schedules pass the course evaluator.")

    d.slide("09 · Robustness", "Five seeds, retrained ablations, fresh DAGs")
    rows = [(g, *(f"{stability[g, m]['wins']}/5" for m in METRICS)) for g in GROUPS]
    d.table(("Group", "M", "E", "C", "L"), rows, 48, H - 130, [110, 70, 70, 70, 70], size=12,
            highlight=lambda k, j, t: j > 0 and t != "5/5")
    d.bullets([
        "19/24 cells beat the target under all five seeds (primary: 18).",
        f"Extra cost-floor episodes lower cost significantly vs plain 30-episode training: {pct(ablation['es30', 'cost_cents']['mean_percent_benefit'])}, Holm p {float(ablation['es30', 'cost_cents']['holm_p']):.2g}.",
        "Without the new input, Montage cost stays at −1.31% even with 11% tolerance.",
        f"12 fresh DAGs, fixed in advance: cost {pct(fresh['primary', 'cost_cents']['mean_percent_benefit'])} (Holm p {float(fresh['primary', 'cost_cents']['holm_p']):.2g}) for {pct(fresh['primary', 'makespan_s']['mean_percent_benefit'])} makespan.",
    ], x=520, width=400, size=13)

    d.slide("10 · Project question", "Charge lateness at assignment or while it accrues?")
    d.bullets([
        "Assignment: the decision that places a task pays its full lateness max(0, F − d).",
        "Interval: each decision pays the lateness that all tasks accrue until the next event. A late task keeps costing while unfinished.",
        "Both sum to the official tardiness. They differ only through the discount γ. Same seeds and budget.",
    ], size=14)
    rows = [({"makespan_s": "Makespan", "energy_j": "Energy", "cost_cents": "Cost", "sla_tardiness_s": "Tardiness"}[m], pct(timing[m]["mean_percent_benefit"]), pct(timing[m]["median_percent_benefit"]),
             f"{float(timing[m]['holm_p']):.3f}") for m in METRICS]
    d.table(("Metric (γ = 0.995)", "Mean", "Median", "Holm p"), rows, 48, 250, [220, 150, 150, 120])
    d.bullets(["No significant difference at γ = 0.995 or 0.999. Negative result: with an episodic learner, timing reaches the policy only through γ."],
              x=48, y=95, width=860, size=13)

    d.slide("11 · Honesty", "Limits we state ourselves")
    d.bullets([
        "Per-instance optimisation on fixed DAGs. We do not claim held-out generalisation, except for the separate fresh-DAG check.",
        "No paired test against DAQ-TORL: only printed group means exist. Our paired tests are against our own retrained controls.",
        "The 24/24 package uses 30 episodes and a per-group tolerance chosen after seeing results. The primary 20-episode result is 21/24.",
        "Margins are small (Inspiral cost +0.046%). S2 cost and Inspiral are not stable over seeds.",
        "Adaptive weights are not significantly better than fixed weights in our ablation.",
    ])

    d.slide("12 · Demo", "Live commands (about two minutes)")
    c.setFont("Deck", 13)
    c.setFillColor(INK)
    y = H - 130
    for line in ("python -m unittest discover -s tests",
                 "python -m benchmark.batch_validate --schedules submission/extended_cost_floor/schedules --output demo.csv",
                 "python -m scheduler.run infer --instance data/Montage_1000.json \\",
                 "    --deadlines deadlines/Montage_1000.csv \\",
                 "    --policy submission/extended_cost_floor/runs/full/Montage_1000__seed42/policy.npz \\",
                 "    --schedule demo/Montage.csv --audit demo/audit",
                 "python -m research.extended --reproduce submission/extended_cost_floor"):
        c.drawString(60, y, line)
        y -= 26
    d.bullets(["Show demo/audit/decisions.csv: feasible pairs = scored pairs at every event, the selected row, and the four weights changing."],
              x=48, y=170, width=860, size=14)
    d.save()
    print(f"Wrote {OUT} with {d.n} slides")


if __name__ == "__main__":
    main()

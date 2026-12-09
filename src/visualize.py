import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from avr_model import frequency_analysis, poles_of, simulate_disturbance, simulate_step
from config import AVR, DATA_DIR, DIST_STEPS, DIST_TIME, FIGURES_DIR, OBJECTIVE_LABELS, OBJECTIVES, SENS_PARAMS, TIME

COLORS = {
    "Tanpa PID": "#7f7f7f",
    "Ziegler-Nichols": "#ff7f0e",
    "GWO-PID": "#1f77b4",
    "PSO-PID": "#2ca02c",
    "itae": "#1f77b4",
    "wk10": "#9467bd",
    "wk15": "#d62728",
}
DELTA_COLORS = {-0.5: "#08519c", -0.25: "#6baed6", 0.0: "#000000", 0.25: "#fd8d3c", 0.5: "#a63603"}
PARAM_LABELS = {"TA": "$T_A$", "TE": "$T_E$", "TG": "$T_G$", "TS": "$T_S$"}

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 200})


def load(name):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def best_of(runs):
    return min(runs, key=lambda r: r["score"])


def fmt(value, digits=4):
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def write_table(name, header, rows):
    with open(DATA_DIR / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return f"### {name}\n\n" + "\n".join(lines) + "\n"


def add_band(ax):
    ax.axhspan(0.98, 1.02, color="#2ca02c", alpha=0.12, label="Pita ±2%")
    ax.axhline(1.0, color="k", lw=0.6, ls=":")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name)
    plt.close(fig)


def figure_1(exp1, bench):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    add_band(ax)
    for c in bench["controllers"][:2]:
        ax.plot(TIME, simulate_step(c["pid"]), color=COLORS[c["label"]], lw=1.3, label=c["label"])
    for name in OBJECTIVES:
        pid = best_of(exp1["runs"][name])["best"]
        ax.plot(TIME, simulate_step(pid), color=COLORS[name], lw=1.6, label=f"GWO-{OBJECTIVE_LABELS[name]}")
    ax.set_xlabel("Waktu (s)")
    ax.set_ylabel("Tegangan terminal $V_t$ (PU)")
    ax.set_title("Respons step AVR untuk tiga fungsi objektif GWO")
    ax.set_xlim(0, 10)
    ax.legend(loc="upper right")
    save(fig, "fig1_step_objektif.png")


def figure_2(bench):
    label = OBJECTIVE_LABELS[bench["chosen"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    data = {}
    for name, key in [("GWO-PID", "gwo_runs"), ("PSO-PID", "pso_runs")]:
        curves = np.array([r["curve"] for r in bench[key]])
        it = np.arange(1, curves.shape[1] + 1)
        q25, q50, q75 = np.percentile(curves, [25, 50, 75], axis=0)
        ax1.plot(it, q50, color=COLORS[name], lw=1.6, label=f"{name[:3]} median")
        ax1.fill_between(it, q25, q75, color=COLORS[name], alpha=0.25, label=f"{name[:3]} kuartil 25–75%")
        data[name[:3]] = [r["score"] for r in bench[key]]
    ax1.set_yscale("log")
    ax1.set_xlabel("Iterasi")
    ax1.set_ylabel(f"Fitness terbaik ({label})")
    ax1.set_title("Kurva konvergensi (20 run)")
    ax1.legend()

    box = ax2.boxplot(list(data.values()), patch_artist=True, showfliers=False)
    ax2.set_xticks([1, 2], list(data.keys()))
    for patch, name in zip(box["boxes"], ["GWO-PID", "PSO-PID"]):
        patch.set_facecolor(COLORS[name])
        patch.set_alpha(0.5)
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, 20)
    for i, values in enumerate(data.values()):
        ax2.scatter(i + 1 + jitter[:len(values)], values, s=12, color="k", zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylabel(f"Fitness akhir ({label})")
    ax2.set_title(f"Sebaran fitness akhir 20 run (Mann-Whitney p = {bench['mannwhitney']['p']:.3f})".replace(".", ","))
    save(fig, "fig2_konvergensi_sebaran.png")


def figure_3(exp3):
    trace = exp3["trajectory"]
    pop = np.array(trace["population"])
    alphas = np.array(trace["alphas"])
    n_iter = len(pop)
    snapshots = [(0, "#c6dbef"), (n_iter // 2 - 1, "#6baed6"), (n_iter - 1, "#08306b")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, dim, ylabel in [(axes[0], 2, "$K_d$"), (axes[1], 1, "$K_i$")]:
        for idx, color in snapshots:
            ax.scatter(pop[idx][:, 0], pop[idx][:, dim], s=14, color=color, zorder=5 if idx == n_iter - 1 else 2,
                       label=f"Populasi iterasi {idx + 1}")
        ax.plot(alphas[:, 0], alphas[:, dim], color="#d62728", lw=1, marker=".", ms=3, label="Lintasan serigala α")
        ax.scatter(alphas[-1, 0], alphas[-1, dim], marker="*", s=150, color="#d62728", edgecolor="k", zorder=4, label="α akhir")
        ax.set_xlabel("$K_p$")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 1.5)
        ax.set_ylim(0, 1.0)
        ax.set_title(f"Lintasan serigala bidang ($K_p$, {ylabel}), seed {trace['seed']}")
    axes[0].legend(fontsize=7, loc="upper right")

    sizes = exp3["population_sizes"]
    keys = list(sizes.keys())
    axes[2].boxplot([sizes[k]["scores"] for k in keys], patch_artist=True)
    axes[2].set_xticks(range(1, len(keys) + 1), [f"N={k}\n({sizes[k]['iters']} iter)" for k in keys])
    axes[2].set_ylabel(f"Fitness akhir ({OBJECTIVE_LABELS[exp3['chosen']]})")
    axes[2].set_title("Ukuran populasi (total 1.500 evaluasi)")
    save(fig, "fig3_perilaku_gwo.png")


def figure_4(bench, exp4):
    fig = plt.figure(figsize=(12, 5.5))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.3, 1])
    ax_mag = fig.add_subplot(grid[0, 0])
    ax_ph = fig.add_subplot(grid[1, 0], sharex=ax_mag)
    ax_pz = fig.add_subplot(grid[:, 1])
    for c in bench["controllers"][:3]:
        label, color = c["label"], COLORS[c["label"]]
        f = frequency_analysis(c["pid"])
        info = exp4["frequency"][label]
        ax_mag.semilogx(f["w"], f["ol_mag"], color=color, lw=1.4, label=f"{label} (loop terbuka)")
        ax_ph.semilogx(f["w"], f["ol_phase"], color=color, lw=1.4, label=f"{label}: PM = {info['pm_deg']:.1f}°")
        ax_ph.plot(info["w_gc"], info["pm_deg"] - 180.0, "o", color=color, ms=5)
        if label == "GWO-PID":
            ax_mag.semilogx(f["w"], f["cl_mag"], color=color, lw=1.2, ls="--", label="GWO-PID (loop tertutup)")
            ax_mag.plot(info["bw"], f["cl_mag"][0] - 3.0, "s", color=color, ms=5, label=f"BW = {info['bw']:.2f} rad/s")
        poles = np.array(info["poles"])
        ax_pz.scatter(poles[:, 0], poles[:, 1], marker="x", s=50, color=color, label=label)
    ax_mag.axhline(0, color="k", lw=0.6)
    ax_mag.set_ylabel("Magnitudo (dB)")
    ax_mag.set_ylim(-80, 40)
    ax_mag.legend(fontsize=7)
    ax_mag.set_title("Diagram Bode")
    ax_ph.axhline(-180, color="k", lw=0.6)
    ax_ph.set_ylabel("Fase (°)")
    ax_ph.set_xlabel("Frekuensi ω (rad/s)")
    ax_ph.set_ylim(-400, 0)
    ax_ph.legend(fontsize=7)

    radius = 20.0
    for zeta in [0.2, 0.4, 0.6, 0.8]:
        angle = np.arccos(zeta)
        ax_pz.plot([0, -50 * np.cos(angle)], [0, 50 * np.sin(angle)], color="gray", lw=0.6, ls="--")
        ax_pz.plot([0, -50 * np.cos(angle)], [0, -50 * np.sin(angle)], color="gray", lw=0.6, ls="--")
        r = min(10.5 / np.sin(angle), 18.5 / np.cos(angle))
        ax_pz.text(-r * np.cos(angle), r * np.sin(angle), f"ζ={zeta}".replace(".", ","), fontsize=7, color="gray")
    ax_pz.axvline(0, color="k", lw=0.6)
    ax_pz.set_xlim(-radius, 2)
    ax_pz.set_ylim(-12, 12)
    ax_pz.set_xlabel("Bagian real (1/s)")
    ax_pz.set_ylabel("Bagian imajiner (rad/s)")
    ax_pz.set_title("Pole loop tertutup (pole sensor ≈ −100 di luar tampilan)")
    ax_pz.legend(fontsize=8, loc="lower left")
    save(fig, "fig4_frekuensi_pole.png")


def figure_5(bench):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, mag in zip(axes, DIST_STEPS):
        add_band(ax)
        for c in bench["controllers"][:3]:
            ax.plot(TIME, simulate_disturbance(c["pid"], mag, DIST_TIME), color=COLORS[c["label"]], lw=1.4, label=c["label"])
        ax.axvline(DIST_TIME, color="k", lw=0.8, ls="--")
        ax.set_xlim(0, 10)
        ax.set_xlabel("Waktu (s)")
        ax.set_title(f"Gangguan beban {mag:+.2f} PU pada t = {DIST_TIME:.0f} s".replace(".", ","))
    axes[0].set_ylabel("Tegangan terminal $V_t$ (PU)")
    axes[0].legend(loc="upper right")
    save(fig, "fig5_gangguan_beban.png")


def figure_6(bench, exp4):
    pid = bench["controllers"][2]["pid"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, param in zip(axes.ravel(), SENS_PARAMS):
        add_band(ax)
        for delta, color in DELTA_COLORS.items():
            p = dict(AVR)
            p[param] = AVR[param] * (1.0 + delta)
            vt = simulate_step(pid, p)
            if vt is not None:
                ax.plot(TIME, vt, color=color, lw=1.8 if delta == 0 else 1.2, label=f"{delta * 100:+.0f}%" if delta else "Nominal")
        ax.set_title(f"Variasi {PARAM_LABELS[param]}")
        ax.set_xlim(0, 5)
    for ax in axes[1]:
        ax.set_xlabel("Waktu (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("$V_t$ (PU)")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    save(fig, "fig6_sensitivitas.png")


def tables(sanity, exp1, bench, exp3, exp4):
    out = ["# Rekap Tabel Hasil\n"]
    m = sanity["no_pid"]
    r = sanity["rais_table2"]
    out.append(write_table("tabel_sanity", ["Besaran", "Simulasi", "Rais 2022 Tabel 2"], [
        ["Vss (PU)", m["Vss"], r["Vss"]], ["tr (s)", m["tr"], r["tr"]],
        ["ts (s)", m["ts"], r["ts"]], ["Mp (%)", m["Mp"], r["Mp"]], ["Ess pada T=10 s", m["Ess"], None],
    ]))

    rows = []
    for name in OBJECTIVES:
        med = exp1["median_metrics"][name]
        best = best_of(exp1["runs"][name])
        rows.append([OBJECTIVE_LABELS[name], *best["best"], med["Mp"], med["tr"], med["ts"], med["Ess"],
                     med["ITAE"], "ya" if name == exp1["chosen"] else "tidak"])
    out.append(write_table("tabel_objektif", ["Objektif", "Kp terbaik", "Ki terbaik", "Kd terbaik", "Mp median (%)",
                                              "tr median (s)", "ts median (s)", "Ess median", "ITAE median",
                                              "Terpilih"], rows))

    rows = []
    for name in OBJECTIVES:
        bm = best_of(exp1["runs"][name])["metrics"]
        rows.append([OBJECTIVE_LABELS[name], bm["Mp"], bm["tr"], bm["ts"], bm["Ess"], bm["ITAE"]])
    out.append(write_table("tabel_objektif_terbaik", ["Objektif", "Mp (%)", "tr (s)", "ts (s)", "Ess", "ITAE"], rows))

    rows = []
    for c in bench["controllers"]:
        mm = c["metrics"]
        pid = c["pid"] or [None, None, None]
        rows.append([c["label"], *pid, mm["Mp"], mm["tr"], mm["ts"], mm["Ess"], mm["ITAE"], c["objective"]])
    out.append(write_table("tabel_benchmark", ["Pengontrol", "Kp", "Ki", "Kd", "Mp (%)", "tr (s)", "ts (s)", "Ess",
                                               "ITAE", f"Objektif {OBJECTIVE_LABELS[bench['chosen']]}"], rows))

    rows = []
    for name, key in [("GWO", "gwo_runs"), ("PSO", "pso_runs")]:
        s = np.array([x["score"] for x in bench[key]])
        t = np.array([x["time"] for x in bench[key]])
        rows.append([name, s.min(), np.median(s), s.mean(), s.std(ddof=1), s.max(), t.mean()])
    rows.append(["Mann-Whitney U", bench["mannwhitney"]["U"], None, None, None, None, None])
    rows.append(["p-value", bench["mannwhitney"]["p"], None, None, None, None, None])
    out.append(write_table("tabel_statistik", ["Metode", "Min", "Median", "Rata-rata", "STD", "Maks",
                                               "Waktu rata-rata (s)"], rows))

    rows = []
    for n, s in exp3["population_sizes"].items():
        sc, tm = np.array(s["scores"]), np.array(s["times"])
        rows.append([f"N={n}", s["iters"], sc.min(), np.median(sc), sc.mean(), sc.std(ddof=1), tm.mean()])
    out.append(write_table("tabel_populasi", ["Populasi", "Iterasi", "Min", "Median", "Rata-rata", "STD",
                                              "Waktu rata-rata (s)"], rows))

    rows = []
    for label, f in exp4["frequency"].items():
        zeta = np.array(f["zeta"])
        poles = np.array(f["poles"])
        dom = poles[np.argmax(poles[:, 0])]
        rows.append([label, f["gm_db"], f["pm_deg"], f["w_gc"], f["bw"], f["mr_db"], zeta.min(),
                     f"{dom[0]:.3f} ± j{abs(dom[1]):.3f}"])
    out.append(write_table("tabel_frekuensi", ["Pengontrol", "GM (dB)", "PM (°)", "ω_gc (rad/s)", "BW (rad/s)",
                                               "Mr (dB)", "ζ minimum", "Pole terdekat sumbu imajiner"], rows))

    poles_rows = []
    for label, f in exp4["frequency"].items():
        for (re, im), z in zip(f["poles"], f["zeta"]):
            poles_rows.append([label, re, im, z])
    out.append(write_table("tabel_pole", ["Pengontrol", "Real", "Imajiner", "ζ"], poles_rows))

    rows = []
    for label, items in exp4["disturbance"].items():
        for d in items:
            rows.append([label, d["magnitude"], d["peak_dev"], d["final_dev"],
                         "tidak pulih" if d["recovery"] is None else d["recovery"]])
    out.append(write_table("tabel_gangguan", ["Pengontrol", "Gangguan (PU)", "Deviasi puncak (PU)",
                                              "Deviasi akhir (PU)", "Waktu pulih ±2% (s)"], rows))

    nominal = exp4["nominal"]
    rows = [["Nominal", 0, "ya", nominal["Mp"], nominal["tr"], nominal["ts"], None]]
    for s in exp4["sensitivity"]:
        mm = s["metrics"] or {"Mp": None, "tr": None, "ts": None}
        rows.append([s["param"], int(round(s["delta"] * 100)), "ya" if s["stable"] else "tidak", mm["Mp"], mm["tr"], mm["ts"],
                     s["min_zeta"]])
    out.append(write_table("tabel_sensitivitas", ["Parameter", "Perubahan (%)", "Stabil", "Mp (%)", "tr (s)",
                                                  "ts (s)", "ζ minimum"], rows))

    with open(DATA_DIR / "rekap_tabel.md", "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sanity = load("sanity.json")
    exp1 = load("exp1_objektif.json")
    bench = load("exp2_benchmark.json")
    exp3 = load("exp3_populasi.json")
    exp4 = load("exp4_robustness.json")
    figure_1(exp1, bench)
    figure_2(bench)
    figure_3(exp3)
    figure_4(bench, exp4)
    figure_5(bench)
    figure_6(bench, exp4)
    tables(sanity, exp1, bench, exp3, exp4)
    print(f"Grafik di {FIGURES_DIR}, tabel di {DATA_DIR}")


if __name__ == "__main__":
    main()

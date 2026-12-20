import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import result_directory


ROOT = Path(__file__).resolve().parent
BUDGETS = [("p1k", 1_000), ("p5k", 5_000), ("p10k", 10_000), ("p50k", 50_000),
           ("p100k", 100_000), ("p500k", 500_000), ("p1m", 1_000_000)]
LITERATURE = [
    ("ScaleCNN c=4", 21_936, 41.71, "Scaling Laws in the Tiny Regime, 2026"),
    ("ResNet-20", 270_000, 69.06, "Tian et al., CRD, ICLR 2020"),
    ("ResNet-32", 470_000, 71.14, "Tian et al., CRD, ICLR 2020"),
    ("WRN-40-1", 570_000, 71.98, "Tian et al., CRD, ICLR 2020"),
    ("WRN-16-2", 700_000, 73.26, "Tian et al., CRD, ICLR 2020"),
]
MODELS = dict(p1k="Axial Mirror, фильтры 5×5, 300 эпох CE + 200 эпох GCE",
              p5k="FactorNet 10-13-30, 2 блока/стадию, классы через суперклассы; два этапа обучения",
              p10k="FactorNet 16-24-48, 2 блока/стадию, классы через суперклассы",
              p50k="SepNet 25-50-100, mixup, учитель SepNet 500K, 400 эпох",
              p100k="SepNet 37-74-148, mixup, учитель SepNet 500K, 400 эпох",
              p500k="SepNet 91-182-364, mixup, учитель из восьми сетей, 200 эпох",
              p1m="WRN, 2 блока/стадию, 38-76-152 каналов; mixup и обучение у ансамбля наших сетей")
BLUE, GRAY, INK, MUTED = "#257de0", "#8c8c8c", "#191919", "#666666"


def collect():
    rows = []
    for name, budget in BUDGETS:
        results = [json.loads(p.read_text(encoding="utf-8"))
                   for p in sorted(result_directory(name).glob("seed*/result.json"))]
        results = [r for r in results if r.get("test_single") is not None]
        if not results:
            continue
        chosen = ROOT / name / "chosen.json"
        if chosen.exists():
            seed = json.loads(chosen.read_text(encoding="utf-8"))["seed"]
            best = next(r for r in results if r["seed"] == seed)
        else:
            best = max(results, key=lambda r: r["val_single"])
        plain = [r for r in results if not r.get("screened") and r["seed"] < 1000]
        tests = np.array([r["test_single"] for r in plain])
        rows.append(dict(name=name, budget=budget, params=best["params"], seeds=len(plain),
                         seed=best["seed"], val=best["val_single"], test=best["test_single"],
                         test_mean=round(float(tests.mean()), 2), test_min=tests.min(), test_max=tests.max(),
                         gain=round(float(best["test_single"] - tests.mean()), 2),
                         model=MODELS.get(name, "")))
    return rows


def plot(rows):
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.grid(axis="x", which="major", color="#f0f0f0", linewidth=0.8)
    ax.set_axisbelow(True)

    lx = [p for _, p, _, _ in LITERATURE]
    ly = [a for _, _, a, _ in LITERATURE]
    ax.scatter(lx, ly, s=64, marker="D", facecolor="white", edgecolor=GRAY, linewidth=1.5,
               zorder=3, label="Опубликованные результаты")
    places = {"ScaleCNN c=4": ((7, -12), "left"), "ResNet-20": ((0, -16), "center"),
              "ResNet-32": ((-5, -37), "right"), "WRN-40-1": ((6, -26), "left"), "WRN-16-2": ((13, -10), "left")}
    for name, p, acc, _ in LITERATURE:
        offset, align = places[name]
        ax.annotate(name, (p, acc), textcoords="offset points", xytext=offset, ha=align,
                    fontsize=8, color=MUTED,
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=.65, shrinkB=6) if p>=470000 else None)

    x = [r["params"] for r in rows]
    y = [r["test"] for r in rows]
    ax.plot(x, y, color=BLUE, linewidth=2, zorder=4)
    ax.plot(x, y, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=5,
            label="Наши модели: тест, один проход (запуск выбран по валидации)")
    many = [r for r in rows if r["seeds"] > 1]
    ax.vlines([r["params"] for r in many], [r["test_min"] for r in many], [r["test_max"] for r in many],
              color=BLUE, linewidth=5, alpha=0.25, zorder=3, label="Разброс теста по сидам")
    places = dict(p1k=((6, -14), "left"), p500k=((-6, 9), "right"), p1m=((9, -4), "left"))
    for r in rows:
        offset, align = places.get(r["name"], ((-8, 9), "right"))
        ax.annotate(f"{r['test']:.2f}%", (r["params"], r["test"]),
                    textcoords="offset points", xytext=offset, ha=align,
                    fontsize=9, color=INK)

    ax.axhline(1, color="#bbbbbb", linewidth=1, linestyle=":")
    ax.annotate("случайный ответ, 1%", (900, 1), textcoords="offset points", xytext=(0, 4),
                fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(700, 1.5e6)
    ax.set_ylim(0, 85)
    ticks = [b for _, b in BUDGETS]
    ax.set_xticks(ticks, ["1k", "5k", "10k", "50k", "100k", "500k", "1M"])
    ax.minorticks_off()
    ax.tick_params(colors=MUTED)
    ax.set_xlabel("Число обучаемых параметров (лог. шкала)", color=INK)
    ax.set_ylabel("Top-1 точность на тесте CIFAR-100, %", color=INK)
    ax.set_title("CIFAR-100: качество в зависимости от числа параметров", color=INK,
                 loc="left", fontsize=13)
    ax.legend(loc="lower right", frameon=False, fontsize=9, borderaxespad=1.8)
    fig.savefig(ROOT / "curve.png", dpi=160)
    plt.close(fig)


def tables(rows):
    with (ROOT / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| Лимит | Параметров | Модель | Сидов | **Тест, %** | Среднее по сидам, % | Прирост от выбора сида |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        several = r["seeds"] > 1
        lines.append(f"| {r['budget']:,} | {r['params']:,} | ".replace(",", " ") +
                     f"{r['model']} | {r['seeds']} | **{r['test']:.2f}** | "
                     f"{r['test_mean']:.2f} | " + (f"{r['gain']:+.2f} |" if several else "— |"))
    (ROOT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    rows = collect()
    plot(rows)
    tables(rows)

"""Create dependency-free SVG figures from the repeated-seed summary."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

PARTITION_LABELS = {
    "iid": "IID",
    "dirichlet_alpha_1.0": "Dirichlet 1.0",
    "dirichlet_alpha_0.5": "Dirichlet 0.5",
    "dominant_85_7.5": "Dominant",
}
def svg_text(x: float, y: float, value: str, *, size: int = 13, anchor: str = "middle",
             color: str = "#1f2937", weight: str = "normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'font-family="Arial, sans-serif" font-size="{size}px" '
            f'font-weight="{weight}" fill="{color}">{html.escape(value)}</text>')


def metric_chart(aggregates: list[dict], partitions: list[str], output: Path,
                 status: str, methods: list[tuple[str, str, str]]) -> None:
    margin, gap = 35, 35
    panel_width = max(300, 240 + 60 * len(partitions))
    width = 2 * margin + 3 * panel_width + 2 * gap
    height = 620
    plot_top, plot_bottom = 130, 500
    panel_lefts = [margin + index * (panel_width + gap) for index in range(3)]
    metrics = [("accuracy", "Held-out test accuracy", True),
               ("macro_f1", "Held-out macro-F1", False),
               ("s_delta_accuracy", "Round-to-round stability", False)]
    lookup = {(r["partition"], r["method"]): r for r in aggregates}
    max_values = []
    for key, _, percent in metrics:
        values = []
        for partition in partitions:
            for method, _, _ in methods:
                entry = lookup.get((partition, method))
                if entry:
                    record = entry[key]
                    values.append(record["mean"] + (record["sample_sd"] or 0.0))
        max_values.append(max(values, default=0.1))
    scales = [max(0.1, value * 1.2) for value in max_values]

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             svg_text(width / 2, 34, "FedAvg and FedProx across declared label partitions", size=22, weight="bold"),
             svg_text(width / 2, 59,
                      f"{status} | mean and sample SD across completed seeds; fixed duplicate-safe holdout",
                      size=13, color="#4b5563")]
    for (key, title, percent), left, scale in zip(metrics, panel_lefts, scales):
        plot_left, plot_right = left + 54, left + panel_width - 16
        parts.append(svg_text((plot_left + plot_right) / 2, 98, title, size=17, weight="bold"))
        for tick in range(5):
            value = scale * tick / 4
            y = plot_bottom - (plot_bottom - plot_top) * tick / 4
            parts.append(f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" '
                         'stroke="#d1d5db" stroke-width="1"/>')
            label = f"{value * 100:.0f}%" if percent else f"{value:.2f}"
            parts.append(svg_text(plot_left - 8, y + 4, label, size=11, anchor="end", color="#4b5563"))
        parts.append(f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}" stroke="#374151"/>')
        parts.append(f'<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" stroke="#374151"/>')
        for index, partition in enumerate(partitions):
            center = plot_left + (index + 0.5) * (plot_right - plot_left) / len(partitions)
            parts.append(svg_text(center, plot_bottom + 24, PARTITION_LABELS[partition], size=11))
            for method_index, (method, _, color) in enumerate(methods):
                entry = lookup.get((partition, method))
                if not entry:
                    continue
                record = entry[key]
                x = center + (-10 if method_index == 0 else 10)
                mean = record["mean"]
                deviation = record["sample_sd"] or 0.0
                low, high = max(0.0, mean - deviation), min(scale, mean + deviation)
                y = lambda v: plot_bottom - (plot_bottom - plot_top) * v / scale
                parts.append(f'<line x1="{x}" y1="{y(high):.1f}" x2="{x}" y2="{y(low):.1f}" '
                             f'stroke="{color}" stroke-width="2"/>')
                parts.append(f'<line x1="{x - 4}" y1="{y(high):.1f}" x2="{x + 4}" y2="{y(high):.1f}" stroke="{color}"/>')
                parts.append(f'<line x1="{x - 4}" y1="{y(low):.1f}" x2="{x + 4}" y2="{y(low):.1f}" stroke="{color}"/>')
                parts.append(f'<circle cx="{x}" cy="{y(mean):.1f}" r="5" fill="{color}"/>')

    legend_y = 565
    for index, (_, label, color) in enumerate(methods):
        x = width / 2 - 115 + index * 230
        parts.append(f'<circle cx="{x}" cy="{legend_y - 4}" r="5" fill="{color}"/>')
        parts.append(svg_text(x + 12, legend_y, label, size=13, anchor="start"))
    parts.append(svg_text(width / 2, 600,
                          "Error bars show +/- one sample standard deviation; n is the number of completed seeds.",
                          size=11, color="#4b5563"))
    parts.append("</svg>")
    output.write_text("\n".join(parts), encoding="utf-8")


def skew_chart(rows: list[dict], partitions: list[str], output: Path,
               status: str) -> None:
    width, height = 900, 480
    left, right, top, bottom = 95, 860, 75, 365
    max_value = max((row["mean_pairwise_jensen_shannon_bits"] for row in rows), default=0.1)
    scale = max(0.1, max_value * 1.25)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             svg_text(width / 2, 33, "Generated farm label heterogeneity", size=21, weight="bold"),
             svg_text(width / 2, 56, f"{status} | mean pairwise Jensen-Shannon divergence across client training distributions", size=12, color="#4b5563")]
    for tick in range(5):
        value = scale * tick / 4
        y = bottom - (bottom - top) * tick / 4
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#d1d5db"/>')
        parts.append(svg_text(left - 8, y + 4, f"{value:.2f}", size=11, anchor="end", color="#4b5563"))
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#374151"/>')
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#374151"/>')
    for index, partition in enumerate(partitions):
        x = left + (index + 0.5) * (right - left) / len(partitions)
        parts.append(svg_text(x, bottom + 25, PARTITION_LABELS[partition], size=11))
        subset = [r for r in rows if r["partition"] == partition]
        for row_index, row in enumerate(subset):
            offset = (row_index - (len(subset) - 1) / 2) * 12
            y = bottom - (bottom - top) * row["mean_pairwise_jensen_shannon_bits"] / scale
            parts.append(f'<circle cx="{x + offset:.1f}" cy="{y:.1f}" r="5" fill="#0f766e"/>')
    parts.append(svg_text(width / 2, 440, "Each dot is one completed seed. IID should approach zero when client label distributions match.",
                          size=11, color="#4b5563"))
    parts.append("</svg>")
    output.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("federated/results/repeated-seed"))
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    summary_path = args.root / "replicate-summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["completed_replicates"] != summary["expected_replicates"] and not args.allow_incomplete:
        raise SystemExit("The replicate matrix is incomplete; refusing to label its figures as final.")
    partitions = summary["plan"]["partitions"]
    mu = summary["plan"]["fedprox_mu"]
    methods = [("fedavg", "FedAvg", "#2563eb"),
               (f"fedprox_mu_{mu:g}", f"FedProx (mu={mu:g})", "#ea580c")]
    complete = summary["completed_replicates"] == summary["expected_replicates"]
    status = ("FINAL MATRIX" if complete else
              f"PRELIMINARY: {summary['completed_replicates']}/{summary['expected_replicates']} replicates")
    metric_chart(summary["aggregates"], partitions, args.root / "replicate-comparison.svg", status, methods)
    skew_chart(summary["partition_diagnostics"], partitions, args.root / "partition-skew.svg", status)
    print(f"Wrote replicate-comparison.svg and partition-skew.svg for "
          f"{summary['completed_replicates']}/{summary['expected_replicates']} replicates")


if __name__ == "__main__":
    main()

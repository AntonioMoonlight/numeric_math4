from __future__ import annotations

import math
from typing import List, Sequence

import matplotlib.pyplot as plt

from methods import FitResult


def _grid(xs: Sequence[float], name: str) -> List[float]:
    x_min = min(xs)
    x_max = max(xs)
    span = x_max - x_min
    pad = 0.20 * span if span > 0 else 1.0

    left = x_min - pad
    right = x_max + pad

    if name in ("Логарифмическая", "Степенная"):
        left = max(left, 1e-6)

    return [left + i * (right - left) / 600 for i in range(601)]


def _curve(best: FitResult, grid: Sequence[float]) -> List[float]:
    c = best.coefficients or {}

    if best.name == "Линейная":
        return [c["a"] * x + c["b"] for x in grid]
    if best.name == "Полином 2-й степени":
        return [c["a0"] + c["a1"] * x + c["a2"] * x * x for x in grid]
    if best.name == "Полином 3-й степени":
        return [
            c["a0"] + c["a1"] * x + c["a2"] * x * x + c["a3"] * x * x * x
            for x in grid
        ]
    if best.name == "Экспоненциальная":
        return [c["a"] * math.exp(c["b"] * x) for x in grid]
    if best.name == "Логарифмическая":
        return [c["a"] * math.log(x) + c["b"] for x in grid]
    return [c["a"] * (x ** c["b"]) for x in grid]


def _axis_limits_from_points(xs: Sequence[float], ys: Sequence[float]) -> tuple[tuple[float, float], tuple[float, float]]:
    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)

    x_span = x_max - x_min
    y_span = y_max - y_min

    x_pad = 0.20 * x_span if x_span > 0 else 1.0
    y_pad = 0.20 * y_span if y_span > 0 else 1.0

    return (x_min - x_pad, x_max + x_pad), (y_min - y_pad, y_max + y_pad)


def create_all_fits_figure(
    xs: Sequence[float],
    ys: Sequence[float],
    results: Sequence[FitResult],
    best_name: str | None = None,
):
    fig, ax = plt.subplots(figsize=(12, 7))

    ax.scatter(
        xs,
        ys,
        color="black",
        s=45,
        label="Данные",
        zorder=10,
        edgecolors="white",
        linewidths=0.7,
    )

    colors = {
        "Линейная": "#95a5a6",
        "Полином 2-й степени": "#2980b9",
        "Полином 3-й степени": "#8e44ad",
        "Экспоненциальная": "#f39c12",
        "Логарифмическая": "#16a085",
        "Степенная": "#b1308a",
    }

    for r in results:
        if not r.valid or not r.coefficients:
            continue

        grid = _grid(xs, r.name)
        curve = _curve(r, grid)

        is_best = r.name == best_name
        ax.plot(
            grid,
            curve,
            color="#e74c3c" if is_best else colors.get(r.name, "gray"),
            linewidth=3.0 if is_best else 2.0,
            alpha=1.0 if is_best else 0.60,
            zorder=8 if is_best else 2,
            label=r.name,
        )

    (x_left, x_right), (y_bottom, y_top) = _axis_limits_from_points(xs, ys)
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(y_bottom, y_top)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig
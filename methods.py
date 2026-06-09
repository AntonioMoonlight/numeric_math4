from __future__ import annotations

from math import exp, isfinite, log, sqrt
from typing import Dict, List, Sequence, Tuple


def validate_points(xs: Sequence[float], ys: Sequence[float]) -> None:
    if len(xs) != len(ys):
        raise ValueError("x и y должны быть одной длины.")
    if not (8 <= len(xs) <= 12):
        raise ValueError("Точек должно быть от 8 до 12.")
    for v in list(xs) + list(ys):
        if v is None or not isfinite(float(v)):
            raise ValueError("Все значения должны быть числовыми и заполненными.")


def sx(x: Sequence[float]) -> float:
    return sum(x)


def sxx(x: Sequence[float]) -> float:
    return sum(v * v for v in x)


def sxy(x: Sequence[float], y: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(x, y))


def sxn(x: Sequence[float], n: int) -> float:
    return sum(v**n for v in x)


def _determinant(matrix: Sequence[Sequence[float]]) -> float:
    n = len(matrix)
    if n == 0:
        return 0.0
    if n == 1:
        return matrix[0][0]
    if n == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]

    det = 0.0
    sign = 1.0
    for col in range(n):
        minor = [
            [matrix[i][j] for j in range(n) if j != col]
            for i in range(1, n)
        ]
        det += sign * matrix[0][col] * _determinant(minor)
        sign = -sign
    return det


def fit_linear(xs: Sequence[float], ys: Sequence[float], n: int) -> Tuple[float, float]:
    den = n * sxx(xs) - sx(xs) ** 2
    a = (n * sxy(xs, ys) - sx(xs) * sx(ys)) / den
    b = (sx(ys) - a * sx(xs)) / n
    return a, b


def fit_exp(xs: Sequence[float], ys: Sequence[float], n: int) -> Tuple[float, float]:
    ln_y = [log(v) for v in ys]
    b, ln_a = fit_linear(xs, ln_y, n)
    return exp(ln_a), b


def fit_log(xs: Sequence[float], ys: Sequence[float], n: int) -> Tuple[float, float]:
    ln_x = [log(v) for v in xs]
    a, b = fit_linear(ln_x, ys, n)
    return a, b


def fit_power(xs: Sequence[float], ys: Sequence[float], n: int) -> Tuple[float, float]:
    ln_x = [log(v) for v in xs]
    ln_y = [log(v) for v in ys]
    b, ln_a = fit_linear(ln_x, ln_y, n)
    return exp(ln_a), b


def fit_poly(xs: Sequence[float], ys: Sequence[float], n: int, d: int) -> Tuple[float, ...]:
    m = [[0.0] * d for _ in range(d)]
    rhs = [0.0] * d

    for i in range(d):
        for j in range(d):
            m[i][j] = n if (i == 0 and j == 0) else sxn(xs, i + j)
        rhs[i] = sum(ys[k] * (xs[k] ** i) for k in range(n))

    det_m = _determinant(m)
    if abs(det_m) < 1e-12:
        raise ValueError("Система вырождена.")

    result: List[float] = []
    for col in range(d):
        replaced = [row[:] for row in m]
        for row in range(d):
            replaced[row][col] = rhs[row]
        result.append(_determinant(replaced) / det_m)

    return tuple(result)


def _r2_message(r2: float) -> str:
    if r2 >= 0.95:
        return "Связь очень сильная, аппроксимация отличная."
    if r2 >= 0.75:
        return "Связь сильная, аппроксимация хорошая."
    if r2 >= 0.5:
        return "Связь умеренная, аппроксимация допустима."
    return "Связь слабая, аппроксимация неудовлетворительна."

def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    syy = sum(y * y for y in ys)
    sxy = sum(x * y for x, y in zip(xs, ys))

    den = sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))

    return (n * sxy - sx * sy) / den

def _metrics(ys: Sequence[float], phi: Sequence[float]) -> Tuple[List[float], float, float, float]:
    eps = [yi - pi for yi, pi in zip(ys, phi)]
    sse = sum(e * e for e in eps)
    mse = sse / len(ys)

    y_mean = sum(ys) / len(ys)
    sst = sum((yi - y_mean) ** 2 for yi in ys)
    if abs(sst) < 1e-12:
        r2 = 1.0 if abs(sse) < 1e-12 else 0.0
    else:
        r2 = 1.0 - sse / sst

    return eps, sse, mse, r2


def _empty_result(name: str, xs: Sequence[float], ys: Sequence[float]) -> Dict[str, object]:
    return {
        "name": name,
        "valid": False,
        "coefficients": None,
        "x": list(xs),
        "y": list(ys),
        "phi": [],
        "eps": [],
        "sse": None,
        "mse": None,
        "r2": None,
        "pearson_r": None,
        "message": "",
    }


def _make_result(
    name: str,
    coeffs: Dict[str, float],
    xs: Sequence[float],
    ys: Sequence[float],
    phi: List[float],
    pearson_r: float | None = None,
) -> Dict[str, object]:
    eps, sse, mse, r2 = _metrics(ys, phi)
    return {
        "name": name,
        "valid": True,
        "coefficients": coeffs,
        "x": list(xs),
        "y": list(ys),
        "phi": phi,
        "eps": eps,
        "sse": sse,
        "mse": mse,
        "r2": r2,
        "pearson_r": pearson_r,
        "message": _r2_message(r2),
    }


def _poly_formula(degree: int) -> str:
    parts = []
    for i in range(degree + 1):
        if i == 0:
            parts.append("a0")
        elif i == 1:
            parts.append("a1*x")
        else:
            parts.append(f"a{i}*x^{i}")
    return "y = " + " + ".join(parts)


def _poly_predict(coeffs: Tuple[float, ...], xs: Sequence[float]) -> List[float]:
    return [sum(c * (x ** i) for i, c in enumerate(coeffs)) for x in xs]


def build_all_fits(xs: Sequence[float], ys: Sequence[float]) -> List[Dict[str, object]]:
    validate_points(xs, ys)
    n = len(xs)
    results: List[Dict[str, object]] = []

    try:
        a, b = fit_linear(xs, ys, n)
        phi = [a * x + b for x in xs]
        results.append(
            _make_result(
                "Линейная",
                {"a": a, "b": b},
                xs,
                ys,
                phi,
                pearson_r=pearson_correlation(xs, ys),
            )
        )
    except Exception:
        results.append(_empty_result("Линейная", xs, ys))

    try:
        coeffs = fit_poly(xs, ys, n, 3)
        phi = _poly_predict(coeffs, xs)
        results.append(
            _make_result(
                "Полином 2-й степени",
                {"a0": coeffs[0], "a1": coeffs[1], "a2": coeffs[2]},
                xs,
                ys,
                phi,
            )
        )
    except Exception:
        results.append(_empty_result("Полином 2-й степени", xs, ys))

    try:
        coeffs = fit_poly(xs, ys, n, 4)
        phi = _poly_predict(coeffs, xs)
        results.append(
            _make_result(
                "Полином 3-й степени",
                {"a0": coeffs[0], "a1": coeffs[1], "a2": coeffs[2], "a3": coeffs[3]},
                xs,
                ys,
                phi,
            )
        )
    except Exception:
        results.append(_empty_result("Полином 3-й степени", xs, ys))

    try:
        a, b = fit_exp(xs, ys, n)
        phi = [a * exp(b * x) for x in xs]
        results.append(
            _make_result(
                "Экспоненциальная",
                {"a": a, "b": b},
                xs,
                ys,
                phi,
            )
        )
    except Exception:
        results.append(_empty_result("Экспоненциальная", xs, ys))

    try:
        a, b = fit_log(xs, ys, n)
        phi = [a * log(x) + b for x in xs]
        results.append(
            _make_result(
                "Логарифмическая",
                {"a": a, "b": b},
                xs,
                ys,
                phi,
            )
        )
    except Exception:
        results.append(_empty_result("Логарифмическая", xs, ys))

    try:
        a, b = fit_power(xs, ys, n)
        phi = [a * (x ** b) for x in xs]
        results.append(
            _make_result(
                "Степенная",
                {"a": a, "b": b},
                xs,
                ys,
                phi,
            )
        )
    except Exception:
        results.append(_empty_result("Степенная", xs, ys))

    return results


def best_fit(results: Sequence[Dict[str, object]]) -> Dict[str, object]:
    valid = [r for r in results if r["valid"] and r["mse"] is not None]
    if not valid:
        raise ValueError("Нет допустимых моделей.")
    return min(valid, key=lambda r: r["mse"])  # type: ignore[index]


def coeff_columns(coeffs: Dict[str, float] | None) -> Dict[str, str]:
    values = [f"{v:.3f}" for v in coeffs.values()] if coeffs else []
    values += ["-"] * (4 - len(values))
    return {"a": values[0], "b": values[1], "c": values[2], "d": values[3]}
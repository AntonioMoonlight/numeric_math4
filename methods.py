from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
from typing import Callable, Dict, List, Sequence, Tuple


@dataclass
class FitResult:
    name: str
    valid: bool
    coefficients: Dict[str, float] | None
    formula: str
    x: List[float]
    y: List[float]
    phi: List[float]
    eps: List[float]
    sse: float | None
    mean_abs_error: float | None
    mse: float | None
    rmse: float | None
    r2: float | None
    pearson_r: float | None
    message: str


def validate_points(xs: Sequence[float], ys: Sequence[float]) -> None:
    if len(xs) != len(ys):
        raise ValueError("x и y должны быть одной длины.")
    if not (8 <= len(xs) <= 12):
        raise ValueError("Точек должно быть от 8 до 12.")
    for v in list(xs) + list(ys):
        if v is None or not isfinite(float(v)):
            raise ValueError("Все значения должны быть числовыми и заполненными.")


def _gauss_solve(a: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    a = [row[:] for row in a]
    b = b[:]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise ValueError("Система вырождена.")
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            b[col], b[pivot] = b[pivot], b[col]

        div = a[col][col]
        for j in range(col, n):
            a[col][j] /= div
        b[col] /= div

        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            for j in range(col, n):
                a[r][j] -= factor * a[col][j]
            b[r] -= factor * b[col]

    return b


def _poly_eval(coeffs: Sequence[float], x: float) -> float:
    s = 0.0
    p = 1.0
    for c in coeffs:
        s += c * p
        p *= x
    return s


def _metrics(y: Sequence[float], phi: Sequence[float]) -> Tuple[List[float], float, float, float, float, float]:
    eps = [yi - pi for yi, pi in zip(y, phi)]
    n = len(y)
    sse = sum(e * e for e in eps)
    mse = sse / n
    rmse = sqrt(mse)
    mae = sum(abs(e) for e in eps) / n

    y_mean = sum(y) / n
    sst = sum((yi - y_mean) ** 2 for yi in y)
    if abs(sst) < 1e-12:
        r2 = 1.0 if sse < 1e-12 else 0.0
    else:
        r2 = 1.0 - sse / sst

    return eps, sse, mae, mse, rmse, r2


def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    syy = sum(y * y for y in ys)
    sxy = sum(x * y for x, y in zip(xs, ys))

    num = n * sxy - sx * sy
    den = sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))
    if abs(den) < 1e-12:
        raise ValueError("Коэффициент корреляции Пирсона не определён.")
    return num / den


def _r2_message(r2: float) -> str:
    if r2 >= 0.95:
        return "Связь очень сильная, аппроксимация отличная."
    if r2 >= 0.75:
        return "Связь сильная, аппроксимация хорошая."
    if r2 >= 0.5:
        return "Связь умеренная, аппроксимация допустима."
    return "Связь слабая, аппроксимация неудовлетворительна."


def _linear_regression(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float]:
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))

    den = n * sxx - sx * sx
    if abs(den) < 1e-12:
        raise ValueError("Невозможно построить аппроксимацию.")
    slope = (n * sxy - sx * sy) / den
    intercept = (sy - slope * sx) / n
    return slope, intercept


def _invalid_result(name: str, formula: str, xs: Sequence[float], ys: Sequence[float], message: str) -> FitResult:
    return FitResult(
        name=name,
        valid=False,
        coefficients=None,
        formula=formula,
        x=list(xs),
        y=list(ys),
        phi=[],
        eps=[],
        sse=None,
        mean_abs_error=None,
        mse=None,
        rmse=None,
        r2=None,
        pearson_r=None,
        message=message,
    )


def _fit_linearized(
    xs: Sequence[float],
    ys: Sequence[float],
    name: str,
    formula: str,
    tx: Callable[[float], float],
    ty: Callable[[float], float],
    phi: Callable[[float, float, float], float],
    coeffs: Callable[[float, float], Dict[str, float]],
    pearson: bool = False,
) -> FitResult:
    transformed_x = [tx(x) for x in xs]
    transformed_y = [ty(y) for y in ys]
    slope, intercept = _linear_regression(transformed_x, transformed_y)
    pred = [phi(x, slope, intercept) for x in xs]
    eps, sse, mae, mse, rmse, r2 = _metrics(ys, pred)

    return FitResult(
        name=name,
        valid=True,
        coefficients=coeffs(slope, intercept),
        formula=formula,
        x=list(xs),
        y=list(ys),
        phi=pred,
        eps=eps,
        sse=sse,
        mean_abs_error=mae,
        mse=mse,
        rmse=rmse,
        r2=r2,
        pearson_r=pearson_correlation(xs, ys) if pearson else None,
        message=_r2_message(r2),
    )


def fit_linear(xs: Sequence[float], ys: Sequence[float]) -> FitResult:
    return _fit_linearized(
        xs=xs,
        ys=ys,
        name="Линейная",
        formula="y = a*x + b",
        tx=lambda x: x,
        ty=lambda y: y,
        phi=lambda x, a, b: a * x + b,
        coeffs=lambda a, b: {"a": a, "b": b},
        pearson=True,
    )


def fit_exponential(xs: Sequence[float], ys: Sequence[float]) -> FitResult:
    if any(y <= 0 for y in ys):
        return _invalid_result("Экспоненциальная", "y = a*e^(b*x)", xs, ys, "Нельзя: y <= 0.")
    return _fit_linearized(
        xs=xs,
        ys=ys,
        name="Экспоненциальная",
        formula="y = a*e^(b*x)",
        tx=lambda x: x,
        ty=lambda y: log(y),
        phi=lambda x, a, b: exp(b * x + a),
        coeffs=lambda a, b: {"a": exp(a), "b": b},
    )


def fit_logarithmic(xs: Sequence[float], ys: Sequence[float]) -> FitResult:
    if any(x <= 0 for x in xs):
        return _invalid_result("Логарифмическая", "y = a*ln(x) + b", xs, ys, "Нельзя: x <= 0.")
    return _fit_linearized(
        xs=xs,
        ys=ys,
        name="Логарифмическая",
        formula="y = a*ln(x) + b",
        tx=lambda x: log(x),
        ty=lambda y: y,
        phi=lambda x, a, b: a * log(x) + b,
        coeffs=lambda a, b: {"a": a, "b": b},
    )


def fit_power(xs: Sequence[float], ys: Sequence[float]) -> FitResult:
    if any(x <= 0 for x in xs) or any(y <= 0 for y in ys):
        return _invalid_result("Степенная", "y = a*x^b", xs, ys, "Нельзя: x <= 0 или y <= 0.")
    return _fit_linearized(
        xs=xs,
        ys=ys,
        name="Степенная",
        formula="y = a*x^b",
        tx=lambda x: log(x),
        ty=lambda y: log(y),
        phi=lambda x, a, b: exp(a) * (x ** b),
        coeffs=lambda a, b: {"a": exp(a), "b": b},
    )


def fit_polynomial(xs: Sequence[float], ys: Sequence[float], degree: int) -> FitResult:
    m = degree + 1
    a = [[0.0] * m for _ in range(m)]
    b = [0.0] * m

    powers = [sum(x ** k for x in xs) for k in range(2 * degree + 1)]
    for i in range(m):
        for j in range(m):
            a[i][j] = powers[i + j]
        b[i] = sum((x ** i) * y for x, y in zip(xs, ys))

    coeffs = _gauss_solve(a, b)
    pred = [_poly_eval(coeffs, x) for x in xs]
    eps, sse, mae, mse, rmse, r2 = _metrics(ys, pred)

    formula = " + ".join(
        f"a{i}*x^{i}" if i > 1 else ("a1*x" if i == 1 else "a0") for i in range(m)
    )

    return FitResult(
        name=f"Полином {degree}-й степени",
        valid=True,
        coefficients={f"a{i}": coeffs[i] for i in range(m)},
        formula=f"y = {formula}",
        x=list(xs),
        y=list(ys),
        phi=pred,
        eps=eps,
        sse=sse,
        mean_abs_error=mae,
        mse=mse,
        rmse=rmse,
        r2=r2,
        pearson_r=None,
        message=_r2_message(r2),
    )


def build_all_fits(xs: Sequence[float], ys: Sequence[float]) -> List[FitResult]:
    validate_points(xs, ys)
    return [
        fit_linear(xs, ys),
        fit_polynomial(xs, ys, 2),
        fit_polynomial(xs, ys, 3),
        fit_exponential(xs, ys),
        fit_logarithmic(xs, ys),
        fit_power(xs, ys),
    ]


def best_fit(results: Sequence[FitResult]) -> FitResult:
    valid = [r for r in results if r.valid and r.mean_abs_error is not None]
    if not valid:
        raise ValueError("Нет допустимых моделей.")
    return min(valid, key=lambda r: r.mean_abs_error)
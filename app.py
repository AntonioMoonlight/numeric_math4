from __future__ import annotations

import pandas as pd
import streamlit as st
from math import sqrt

from methods import best_fit, build_all_fits, coeff_columns, validate_points
from plotting import create_all_fits_figure


MODELS = [
    "Линейная",
    "Полином 2-й степени",
    "Полином 3-й степени",
    "Экспоненциальная",
    "Логарифмическая",
    "Степенная",
]


def _table_height(rows: int) -> int:
    return 35 * rows + 38


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _formula_latex(result: dict) -> str:
    c = result["coefficients"] or {}
    name = result["name"]

    if name == "Линейная":
        return rf"y = {_fmt(c['a'])}x + {_fmt(c['b'])}"
    if name == "Полином 2-й степени":
        return rf"y = {_fmt(c['a0'])} + {_fmt(c['a1'])}x + {_fmt(c['a2'])}x^2"
    if name == "Полином 3-й степени":
        return rf"y = {_fmt(c['a0'])} + {_fmt(c['a1'])}x + {_fmt(c['a2'])}x^2 + {_fmt(c['a3'])}x^3"
    if name == "Экспоненциальная":
        return rf"y = {_fmt(c['a'])}e^{{{_fmt(c['b'])}x}}"
    if name == "Логарифмическая":
        return rf"y = {_fmt(c['a'])}\ln(x) + {_fmt(c['b'])}"
    return rf"y = {_fmt(c['a'])}x^{{{_fmt(c['b'])}}}"


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    syy = sum(y * y for y in ys)
    sxy = sum(x * y for x, y in zip(xs, ys))

    den = sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))
    if abs(den) < 1e-12:
        raise ValueError("Коэффициент корреляции Пирсона не определён.")
    return (n * sxy - sx * sy) / den


st.set_page_config(page_title="МНК-аппроксимация", layout="wide")
st.title("Аппроксимация методом наименьших квадратов")

with st.sidebar:
    st.header("Ввод данных")
    mode = st.radio("Источник", ["GUI", "CSV"], horizontal=True)

    default_df = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6, 7, 8],
            "y": [2.1, 2.9, 3.8, 5.2, 5.9, 7.1, 7.8, 9.2],
        }
    )

    if mode == "GUI":
        n = st.number_input("Точек", min_value=8, max_value=12, value=8, step=1)
        data = st.data_editor(
            default_df,
            use_container_width=True,
            hide_index=True,
            num_rows="fixed",
            height='content',
        )
    else:
        uploaded = st.file_uploader("CSV с колонками x,y", type=["csv"])
        data = default_df.copy()
        if uploaded is not None:
            data = pd.read_csv(uploaded)

    st.markdown("### Графики")
    selected_models = [
        name for name in MODELS if st.checkbox(name, value=True, key=f"plot_{name}")
    ]

    run = st.button("Рассчитать", use_container_width=True)

if run:
    try:
        if not {"x", "y"}.issubset(data.columns):
            raise ValueError("Нужны столбцы x и y.")

        data = data[["x", "y"]].dropna()
        xs = [float(v) for v in data["x"].tolist()]
        ys = [float(v) for v in data["y"].tolist()]
        validate_points(xs, ys)

        results = build_all_fits(xs, ys)
        best = best_fit(results)

        pearson_value = f"{_pearson(xs, ys):.3f}"

        st.subheader("Результат")
        st.latex(_formula_latex(best))

        top1, top2, top3 = st.columns(3)
        with top1:
            st.metric("SSE (S)", f"{best['sse']:.3f}")
        with top2:
            st.metric("MSE (δ)", f"{best['mse']:.3f}")
        with top3:
            st.metric("R²", f"{best['r2']:.3f}")

        st.info(best["message"])

        st.subheader("Графики всех функций")
        filtered_results = [r for r in results if r["name"] in selected_models]
        if filtered_results:
            fig = create_all_fits_figure(xs, ys, filtered_results, best_name=best["name"])
            st.pyplot(fig, use_container_width=True)
        else:
            st.warning("Не выбрано ни одной функции для отображения.")

        col_left, col_right = st.columns([1.0, 2.0])

        with col_left:
            st.subheader("Таблица лучшей модели")
            detail = pd.DataFrame(
                {
                    "x": xs,
                    "y": ys,
                    "φ(x)": best["phi"],
                    "eps": best["eps"],
                }
            ).round(3)
            st.dataframe(
                detail,
                hide_index=True,
                use_container_width=True,
                height=_table_height(len(detail)),
            )

        with col_right:
            st.subheader("Таблица результатов всех моделей")
            rows = []
            for r in results:
                coeffs = coeff_columns(r["coefficients"])
                rows.append(
                    {
                        "модель": r["name"],
                        "SSE (S)": None if r["sse"] is None else round(r["sse"], 3),
                        "MSE (δ)": None if r["mse"] is None else round(r["mse"], 3),
                        "R²": None if r["r2"] is None else round(r["r2"], 4),
                        "a": coeffs["a"],
                        "b": coeffs["b"],
                        "c": coeffs["c"],
                        "d": coeffs["d"],
                        "r": pearson_value if r["name"] == "Линейная" else "-",
                    }
                )

            summary = pd.DataFrame(rows)
            st.dataframe(
                summary,
                hide_index=True,
                use_container_width=True,
                height=_table_height(len(summary)),
            )

    except Exception as exc:
        st.error(f"Ошибка: {exc}")
else:
    st.info("Введите данные в боковой панели и нажмите «Рассчитать».")
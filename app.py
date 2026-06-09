from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from methods import best_fit, build_all_fits, validate_points
from plotting import create_all_fits_figure


MODELS = [
    "Линейная",
    "Полином 2-й степени",
    "Полином 3-й степени",
    "Экспоненциальная",
    "Логарифмическая",
    "Степенная",
]


def _best_formula_latex(best) -> str:
    coeffs = best.coefficients or {}

    if best.name == "Линейная":
        return rf"y = {coeffs['a']:.3f}x + {coeffs['b']:.3f}"
    if best.name == "Полином 2-й степени":
        return rf"y = {coeffs['a0']:.3f} + {coeffs['a1']:.3f}x + {coeffs['a2']:.3f}x^2"
    if best.name == "Полином 3-й степени":
        return rf"y = {coeffs['a0']:.3f} + {coeffs['a1']:.3f}x + {coeffs['a2']:.3f}x^2 + {coeffs['a3']:.3f}x^3"
    if best.name == "Экспоненциальная":
        return rf"y = {coeffs['a']:.3f}e^{{{coeffs['b']:.3f}x}}"
    if best.name == "Логарифмическая":
        return rf"y = {coeffs['a']:.3f}\ln(x) + {coeffs['b']:.3f}"
    return rf"y = {coeffs['a']:.3f}x^{{{coeffs['b']:.3f}}}"
    return "y = a x + b"


def _coeff_columns(coeffs: dict | None) -> dict:
    values = []
    if coeffs:
        values = [f"{v:.3f}" for v in coeffs.values()]
    values += ["-"] * (4 - len(values))
    return {"a": values[0], "b": values[1], "c": values[2], "d": values[3]}


def _rounded_df(df: pd.DataFrame) -> pd.DataFrame:
    return df.round(3)


def _table_height(rows: int) -> int:
    return 35 * rows + 38


st.set_page_config(page_title="МНК-аппроксимация", layout="wide")
st.title("Аппроксимация функции методом наименьших квадратов")
st.subheader("Никифоров Антон, P3215")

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
            pd.DataFrame({"x": [0.0] * int(n), "y": [0.0] * int(n)}),
            use_container_width=True,
            hide_index=True,
            num_rows="fixed",
            height=220,
        )
    else:
        uploaded = st.file_uploader("CSV с колонками x,y", type=["csv"])
        data = default_df.copy()
        if uploaded is not None:
            data = pd.read_csv(uploaded)

    st.markdown("### Графики")
    selected_models = [
        name
        for name in MODELS
        if st.checkbox(name, value=True, key=f"plot_{name}")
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
        linear_result = next((r for r in results if r.name == "Линейная"), None)

        st.subheader("Результат")
        st.latex(_best_formula_latex(best))

        top1, top2, top3 = st.columns([1.0, 1.0, 1.0])

        with top1:
            st.metric("SSE (S)", f"{best.sse:.3f}")

        with top2:
            st.metric("MSE (δ)", f"{best.mse:.3f}")

        with top3:
            st.metric("R²", f"{best.r2:.3f}")

        st.info(best.message)

        st.subheader("Графики всех функций")
        filtered_results = [r for r in results if r.name in selected_models]
        if filtered_results:
            fig = create_all_fits_figure(xs, ys, filtered_results, best_name=best.name)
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
                    "φ(x)": best.phi,
                    "eps": best.eps,
                }
            )
            detail = _rounded_df(detail)
            st.dataframe(
                detail,
                hide_index=True,
                use_container_width=True,
                height=_table_height(len(detail)),
            )

        with col_right:
            st.subheader("Таблица результатов всех моделей")
            summary_rows = []
            for r in results:
                coeffs = _coeff_columns(r.coefficients)
                pearson_value = "-"
                if r.name == "Линейная" and linear_result and linear_result.pearson_r is not None:
                    pearson_value = f"{linear_result.pearson_r:.3f}"

                summary_rows.append(
                    {
                        "модель": r.name,
                        "SSE (S)": None if r.sse is None else round(r.sse, 3),
                        "MSE (δ)": None if r.mse is None else round(r.mse, 3),
                        "R²": None if r.r2 is None else round(r.r2, 3),
                        "a": coeffs["a"],
                        "b": coeffs["b"],
                        "c": coeffs["c"],
                        "d": coeffs["d"],
                        "r": pearson_value,
                    }
                )

            summary = pd.DataFrame(summary_rows)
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
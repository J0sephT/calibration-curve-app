# -*- coding: utf-8 -*-
# calibration_app.py — Versión final completa con formularios y persistencia
# Incluye:
# - 3 linealidades (8 concentraciones x 3 réplicas)
# - Media, SD, RSD por concentración
# - Regresión OLS (y = a·x + b) por linealidad
# - x_exp = (Mean - b)/a y %Recovery
# - Estadísticos: R, R², R²aj, SE, N
# - ANOVA manual: df, SS, MS, F, p, Fcrit
# - Tabla de coeficientes (valor, SE, t, p, IC95%)
# - Residuos, residuos estandarizados, percentiles
# - Gráficos: curva + IC95%, residuos, residuos estandarizados, QQ-plot
# - Linealidad combinada (promedio de medias de 3 linealidades)
# - LOD/LOQ = (3.3/10)*SD(b)/mean(a)
# - Export a Excel (todas las tablas)

import os
import io
import time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm

st.set_page_config(page_title="Calibration Curve Suite", layout="wide")

# =========================
# Utilidades
# =========================
def compute_summary_stats(df):
    """Media, SD, RSD% por concentración."""
    out = df.copy()
    reps = ["R1", "R2", "R3"]
    out["Mean"] = out[reps].mean(axis=1, skipna=True)
    out["SD"] = out[reps].std(axis=1, ddof=1)
    out["RSD_%"] = out.apply(
        lambda r: (100.0 * r["SD"] / r["Mean"]) if (pd.notna(r["Mean"]) and r["Mean"] != 0) else np.nan,
        axis=1
    )
    return out

def ols_regression(true_x, mean_y):
    """OLS: y = a*x + b con ANOVA manual y tablas completas (sin anova_lm)."""
    x = np.asarray(true_x, dtype=float)
    y = np.asarray(mean_y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 2 or np.allclose(x, x[0]):
        return None

    X = sm.add_constant(x)
    res = sm.OLS(y, X, hasconst=True).fit()

    slope = float(res.params[1])
    intercept = float(res.params[0])
    R2 = float(res.rsquared)
    adjR2 = float(res.rsquared_adj)
    R = float(np.sign(slope) * np.sqrt(R2)) if R2 >= 0 else np.nan
    SE = float(np.sqrt(res.mse_resid))

    # ANOVA manual
    ss_res = float(np.sum(res.resid**2))
    ss_tot = float(np.sum((y - np.mean(y))**2))
    ss_reg = ss_tot - ss_res
    df_reg, df_res = 1, n - 2
    ms_reg = ss_reg / df_reg
    ms_res = ss_res / df_res if df_res > 0 else np.nan
    F = ms_reg / ms_res if (ms_res and ms_res > 0) else np.nan
    pF = 1 - stats.f.cdf(F, df_reg, df_res) if np.isfinite(F) else np.nan
    Fcrit = stats.f.ppf(0.95, df_reg, df_res) if (df_reg > 0 and df_res > 0) else np.nan

    ANOVA = pd.DataFrame({
        "Source": ["Regression", "Residual"],
        "df": [df_reg, df_res],
        "SS": [ss_reg, ss_res],
        "MS": [ms_reg, ms_res],
        "F": [F, np.nan],
        "p-value": [pF, np.nan],
        "Fcrit(0.05)": [Fcrit, np.nan]
    })

    # Coeficientes (robusto a versiones)
    ci = np.asarray(res.conf_int(alpha=0.05))
    coef_table = pd.DataFrame({
        "Coefficient": ["Intercept", "Slope"],
        "Value": np.asarray(res.params),
        "StdError": np.asarray(res.bse),
        "t-stat": np.asarray(res.tvalues),
        "p-value": np.asarray(res.pvalues),
        "CI95_Lower": ci[:, 0],
        "CI95_Upper": ci[:, 1],
    })

    # Residuos
    infl = res.get_influence()
    resid_std = infl.resid_studentized_internal
    yhat = res.fittedvalues
    residuals = pd.DataFrame({
        "TrueConc": x,
        "MeanY": y,
        "Predicted": yhat,
        "Residual": y - yhat,
        "StdResid": resid_std
    })

    # Percentiles de residuos
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    resid_percentiles = pd.DataFrame({
        "Percentile": percentiles,
        "ResidualValue": np.percentile(residuals["Residual"], percentiles)
    })

    # Curva ajustada + IC 95%
    x_grid = np.linspace(np.nanmin(x), np.nanmax(x), 200)
    pred = res.get_prediction(sm.add_constant(x_grid)).summary_frame(alpha=0.05)
    pred_grid = pd.DataFrame({
        "x": x_grid,
        "yhat": pred["mean"],
        "ci_low": pred["mean_ci_lower"],
        "ci_up": pred["mean_ci_upper"]
    })

    return {
        "slope": slope, "intercept": intercept,
        "R": R, "R2": R2, "AdjR2": adjR2, "SE": SE, "N": n,
        "ANOVA": ANOVA,
        "CoeffTable": coef_table,
        "Residuals": residuals,
        "ResidualPercentiles": resid_percentiles,
        "PredGrid": pred_grid
    }

def add_experimental_x_and_recovery(df_stats, slope, intercept):
    """x_exp y %Recovery usando mean (y)."""
    out = df_stats.copy()
    if not (np.isfinite(slope) and slope != 0):
        out["x_exp"] = np.nan
        out["Recovery_%"] = np.nan
        return out
    out["x_exp"] = (out["Mean"] - intercept) / slope
    out["Recovery_%"] = (out["x_exp"] / out["TrueConc"]) * 100.0
    return out

def lod_loq_from_three(intercepts, slopes):
    """Devuelve (SD_b, mean_a, LOD, LOQ)."""
    intercepts, slopes = np.asarray(intercepts), np.asarray(slopes)
    if len(intercepts) < 2 or not np.isfinite(np.nanmean(slopes)) or np.nanmean(slopes) == 0:
        return np.nan, np.nan, np.nan, np.nan
    sd_b = float(np.nanstd(intercepts, ddof=1))
    mean_a = float(np.nanmean(slopes))
    return sd_b, mean_a, 3.3 * sd_b / mean_a, 10 * sd_b / mean_a

# --- Gráficos (matplotlib, sin seaborn) ---
def fig_calibration_scatter_with_fit(line_df, reg):
    fig, ax = plt.subplots()
    ax.scatter(line_df["TrueConc"], line_df["Mean"], label="Mean")
    pg = reg["PredGrid"]
    ax.plot(pg["x"], pg["yhat"], label="Fit")
    ax.fill_between(pg["x"], pg["ci_low"], pg["ci_up"], alpha=0.2, label="95% CI")
    ax.set_xlabel("True Conc."); ax.set_ylabel("Response")
    ax.legend(); ax.set_title("Calibration curve")
    return fig

def fig_residuals(residuals):
    fig, ax = plt.subplots()
    ax.scatter(residuals["Predicted"], residuals["Residual"])
    ax.axhline(0, ls="--")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Residual")
    ax.set_title("Residuals plot")
    return fig

def fig_std_residuals(residuals):
    fig, ax = plt.subplots()
    ax.scatter(residuals["Predicted"], residuals["StdResid"])
    ax.axhline(0, ls="--")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Std Residual")
    ax.set_title("Standardized residuals")
    return fig

def fig_qq(residuals):
    fig, ax = plt.subplots()
    stats.probplot(residuals["Residual"], dist="norm", plot=ax)
    ax.set_title("Normal probability plot")
    return fig

# =========================
# Estado inicial (persistente)
# =========================
def blank_linearity():
    return pd.DataFrame({
        "TrueConc": [1,2,3,4,5,6,7,8],
        "R1": [np.nan]*8, "R2": [np.nan]*8, "R3": [np.nan]*8
    })

if "lin" not in st.session_state:
    st.session_state["lin"] = {
        "lin1": blank_linearity().copy(),
        "lin2": blank_linearity().copy(),
        "lin3": blank_linearity().copy(),
    }

if "results" not in st.session_state:
    st.session_state["results"] = {}  # guardará resultados por título de linealidad

# =========================
# Interfaz
# =========================
st.title("Calibration Curve — Anrango, Garrido, Murillo, Verdugo")

tabs = st.tabs([
    "Linearity I", "Linearity II", "Linearity III",
    "Combined Linearity", "LOD / LOQ", "Exports"
])

def render_linearity(tab, key, title):
    with tab:
        st.subheader(title)

        # -------- Form para editar y enviar --------
        with st.form(f"form_{key}", clear_on_submit=False):
            df_in = st.data_editor(
                st.session_state["lin"][key],
                key=f"editor_{key}",
                use_container_width=True,
                num_rows="fixed"
            )

            c1, c2 = st.columns([1,1])
            submitted = c1.form_submit_button(f"Calcular {title}")
            reset = c2.form_submit_button("Reset datos", type="secondary")

        # Botón Reset: limpia datos y resultados de esa linealidad
        if reset:
            st.session_state["lin"][key] = blank_linearity().copy()
            st.session_state["results"].pop(title, None)
            st.success("Datos reseteados.")
            st.rerun()

        # Si el usuario presiona "Calcular", procesamos y guardamos resultados en estado
        if submitted:
            st.session_state["lin"][key] = df_in.copy()
            stats_df = compute_summary_stats(df_in)
            reg = ols_regression(stats_df["TrueConc"], stats_df["Mean"])
            if reg is None:
                st.warning("Necesitas al menos 2 puntos válidos y concentraciones distintas.")
                return

            enriched = add_experimental_x_and_recovery(stats_df, reg["slope"], reg["intercept"])

            st.session_state["results"][title] = {
                "Summary": enriched,
                "ANOVA": reg["ANOVA"],
                "Coeff": reg["CoeffTable"],
                "Residuals": reg["Residuals"],
                "ResidualPercentiles": reg["ResidualPercentiles"],
                "RegressionMeta": pd.DataFrame([{
                    "Slope_a": reg["slope"], "Intercept_b": reg["intercept"],
                    "R": reg["R"], "R2": reg["R2"], "AdjR2": reg["AdjR2"],
                    "SE": reg["SE"], "N": reg["N"]
                }]),
                "PredGrid": reg["PredGrid"]
            }
            st.success("Cálculos realizados y guardados.")

        # ----- Mostrar resultados persistentes (si existen) -----
        res = st.session_state["results"].get(title)
        if res:
            st.markdown("### Summary per concentration")
            st.dataframe(res["Summary"], use_container_width=True)

            st.markdown("### Regression statistics")
            meta = res["RegressionMeta"].iloc[0]
            cols = st.columns(6)
            cols[0].metric("Slope (a)", f"{meta['Slope_a']:.6g}")
            cols[1].metric("Intercept (b)", f"{meta['Intercept_b']:.6g}")
            cols[2].metric("R", f"{meta['R']:.6g}")
            cols[3].metric("R²", f"{meta['R2']:.6g}")
            cols[4].metric("Adj. R²", f"{meta['AdjR2']:.6g}")
            cols[5].metric("SE", f"{meta['SE']:.6g}")

            st.markdown("### ANOVA")
            st.dataframe(res["ANOVA"], use_container_width=True)

            st.markdown("### Coefficients")
            st.dataframe(res["Coeff"], use_container_width=True)

            st.markdown("### Residuals")
            st.dataframe(res["Residuals"], use_container_width=True)

            st.markdown("### Residuals percentiles")
            st.dataframe(res["ResidualPercentiles"], use_container_width=True)

            # Gráficos (se reconstruyen a partir de lo guardado)
            st.markdown("### Plots")
            # Curva + IC
            pg = res["PredGrid"]
            line_df = res["Summary"][["TrueConc", "Mean"]].copy()
            fig1, ax1 = plt.subplots()
            ax1.scatter(line_df["TrueConc"], line_df["Mean"], label="Mean")
            ax1.plot(pg["x"], pg["yhat"], label="Fit")
            ax1.fill_between(pg["x"], pg["ci_low"], pg["ci_up"], alpha=0.2, label="95% CI")
            ax1.set_xlabel("True Conc."); ax1.set_ylabel("Response"); ax1.legend(); ax1.set_title("Calibration curve")
            st.pyplot(fig1)

            # Residuos
            fig2 = fig_residuals(res["Residuals"])
            st.pyplot(fig2)

            # Residuos estandarizados
            fig3 = fig_std_residuals(res["Residuals"])
            st.pyplot(fig3)

            # QQ-plot
            fig4 = fig_qq(res["Residuals"])
            st.pyplot(fig4)
        else:
            st.info("Llena la tabla y pulsa **Calcular** para ver resultados.")

# Render linealidades
render_linearity(tabs[0], "lin1", "Linearity I")
render_linearity(tabs[1], "lin2", "Linearity II")
render_linearity(tabs[2], "lin3", "Linearity III")

# ----- Combined Linearity -----
with tabs[3]:
    st.subheader("Combined Linearity (Mean across the 3)")
    r = st.session_state["results"]
    if all(k in r for k in ["Linearity I", "Linearity II", "Linearity III"]):
        s1 = r["Linearity I"]["Summary"][["TrueConc","Mean"]].rename(columns={"Mean":"Mean_L1"})
        s2 = r["Linearity II"]["Summary"][["TrueConc","Mean"]].rename(columns={"Mean":"Mean_L2"})
        s3 = r["Linearity III"]["Summary"][["TrueConc","Mean"]].rename(columns={"Mean":"Mean_L3"})
        merged = s1.merge(s2, on="TrueConc", how="inner").merge(s3, on="TrueConc", how="inner")
        merged["Mean_Combined"] = merged[["Mean_L1","Mean_L2","Mean_L3"]].mean(axis=1)
        merged["SD_Combined"] = merged[["Mean_L1","Mean_L2","Mean_L3"]].std(axis=1, ddof=1)
        merged["RSD_Combined_%"] = 100 * merged["SD_Combined"] / merged["Mean_Combined"]
        st.dataframe(merged, use_container_width=True)
        st.session_state["results"]["Combined"] = {"Table": merged}
    else:
        st.info("Necesitas calcular las 3 linealidades para ver la combinada.")

# ----- LOD / LOQ -----
with tabs[4]:
    st.subheader("LOD / LOQ (from 3 linearities)")
    r = st.session_state["results"]
    if all(k in r for k in ["Linearity I", "Linearity II", "Linearity III"]):
        b = [r["Linearity I"]["RegressionMeta"]["Intercept_b"][0],
             r["Linearity II"]["RegressionMeta"]["Intercept_b"][0],
             r["Linearity III"]["RegressionMeta"]["Intercept_b"][0]]
        a = [r["Linearity I"]["RegressionMeta"]["Slope_a"][0],
             r["Linearity II"]["RegressionMeta"]["Slope_a"][0],
             r["Linearity III"]["RegressionMeta"]["Slope_a"][0]]
        sd_b, mean_a, lod, loq = lod_loq_from_three(b, a)
        cols = st.columns(4)
        cols[0].metric("SD(b)", f"{sd_b:.6g}")
        cols[1].metric("Mean slope (a)", f"{mean_a:.6g}")
        cols[2].metric("LOD", f"{lod:.6g}")
        cols[3].metric("LOQ", f"{loq:.6g}")
        st.session_state["results"]["LOD_LOQ"] = {
            "Inputs": pd.DataFrame({"Intercepts": b, "Slopes": a}),
            "Summary": pd.DataFrame([{"SD_b": sd_b, "Mean_a": mean_a, "LOD": lod, "LOQ": loq}])
        }
    else:
        st.info("Calcula primero las 3 linealidades para obtener LOD/LOQ.")

# ----- Exports -----
with tabs[5]:
    st.subheader("Export results")
    if st.session_state["results"]:
        ts = time.strftime("%Y%m%d-%H%M%S")
        excel_bytes = io.BytesIO()
        with pd.ExcelWriter(excel_bytes, engine="xlsxwriter") as writer:
            for name, pack in st.session_state["results"].items():
                for k, v in pack.items():
                    if isinstance(v, pd.DataFrame):
                        v.to_excel(writer, sheet_name=f"{name[:25]}_{k[:20]}", index=False)
        excel_bytes.seek(0)
        st.download_button(
            "⬇️ Download Excel (all tables)",
            data=excel_bytes.getvalue(),
            file_name=f"calibration_results_{ts}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    else:
        st.info("No hay resultados para exportar. Calcula al menos una linealidad.")

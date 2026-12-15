"""
Dashboard Streamlit: Analisis & Peramalan ARIMA Jumlah Penumpang KA Jabodetabek 2019-2025
Mengikuti alur sheet pada file Excel:
  Data Awal -> Uji Stasioneritas (ADF Level & Differencing 1) -> Identifikasi ARIMA (ACF/PACF)
  -> Estimasi & Evaluasi 4 kandidat model -> (tambahan) Peramalan
Jalankan:  streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from scipy.optimize import minimize

st.set_page_config(page_title="ARIMA Penumpang KAI Jabodetabek", page_icon="🚆", layout="wide")

DEFAULT_FILE = "Data_Penumpang_KAI_2019-2025_-_Pengujian.xlsx"
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
         "Agustus", "September", "Oktober", "November", "Desember"]
# Koefisien yang tertulis (hard-coded) pada sheet Identifikasi_ARIMA di Excel
EXCEL_PARAMS = {"ARIMA(0,1,1)": (0.0, 0.04356202944380785),
                "ARIMA(1,1,1)": (0.07218825540574639, -0.027570173357450968)}
MODELS = {"ARIMA(0,1,0)": (0, 0), "ARIMA(1,1,0)": (1, 0),
          "ARIMA(0,1,1)": (0, 1), "ARIMA(1,1,1)": (1, 1)}
# Nilai kritis Dickey-Fuller (n ~ 80-100)
CRIT = {"Intercept + Trend": {"1%": -4.07, "5%": -3.47, "10%": -3.16},
        "Intercept": {"1%": -3.51, "5%": -2.89, "10%": -2.58}}


# ------------------------------------------------------------------ DATA
@st.cache_data(show_spinner=False)
def load_data(src):
    df = pd.read_excel(src, sheet_name="Data Awal", header=1)
    df = df[["periode", "Tahun", "Bulan", "Penumpang"]].dropna(subset=["Penumpang"]).copy()
    df["periode"] = df["periode"].astype(int)
    df["Tahun"] = df["Tahun"].astype(int)
    df["Penumpang"] = df["Penumpang"].astype(float)
    df["Bulan_No"] = df["Bulan"].map({b: i + 1 for i, b in enumerate(BULAN)})
    df["Tanggal"] = pd.to_datetime(dict(year=df["Tahun"], month=df["Bulan_No"], day=1))
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ STATISTIK
def ols(X, y, names):
    X = np.column_stack([np.ones(len(y)), X])
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    sse = float(res @ res)
    sst = float(((y - y.mean()) ** 2).sum())
    sigma2 = sse / (n - k)
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    t = beta / se
    p = 2 * (1 - stats.t.cdf(np.abs(t), n - k))
    r2 = 1 - sse / sst
    ssr = sst - sse
    F = (ssr / (k - 1)) / sigma2
    coef = pd.DataFrame({"Koefisien": beta, "Std. Error": se, "t-Stat": t, "P-value": p},
                        index=["Intercept"] + names)
    summ = {"Observasi": n, "R Square": r2, "Adj. R Square": 1 - (1 - r2) * (n - 1) / (n - k),
            "Std. Error Regresi": np.sqrt(sigma2), "F": F,
            "Signifikansi F": 1 - stats.f.cdf(F, k - 1, n - k)}
    return coef, summ


def adf_level(y):
    d = np.diff(y)                          # d[0] = periode 2
    dep = d[2:]                             # periode 4..N
    X = np.column_stack([y[2:-1], np.arange(4, len(y) + 1), d[1:-1]])
    return ols(X, dep, ["Yt-1", "Trend", "ΔYt-1"])


def adf_diff(y):
    d = np.diff(y)
    d2 = np.diff(d)                         # d2[0] = periode 3
    dep = d2[1:]                            # periode 4..N
    X = np.column_stack([d[1:-1], d2[:-1]])
    return ols(X, dep, ["ΔYt-1", "Δ²Yt-1"])


def acf(x, nlag):
    x = np.asarray(x, float)
    m, den = x.mean(), ((x - x.mean()) ** 2).sum()
    return np.array([((x[k:] - m) * (x[:-k] - m)).sum() / den for k in range(1, nlag + 1)])


def pacf_from_acf(r):
    n = len(r)
    out = np.zeros(n)
    phi_prev = np.array([])
    for k in range(1, n + 1):
        if k == 1:
            phi_kk = r[0]
            phi_cur = np.array([phi_kk])
        else:
            num = r[k - 1] - np.sum(phi_prev * r[k - 2::-1][:k - 1])
            den = 1 - np.sum(phi_prev * r[:k - 1])
            phi_kk = num / den
            phi_cur = np.append(phi_prev - phi_kk * phi_prev[::-1], phi_kk)
        out[k - 1] = phi_kk
        phi_prev = phi_cur
    return out


def run_filter(d, phi, theta):
    """d[0]=periode 2. Prediksi ΔYt = phi*Δ(t-1) + theta*e(t-1); e(awal)=Δ pertama."""
    n = len(d)
    e, pred = np.zeros(n), np.zeros(n)
    e[0] = d[0]
    for t in range(1, n):
        pred[t] = phi * d[t - 1] + theta * e[t - 1]
        e[t] = d[t] - pred[t]
    return pred, e


def fit_model(d, name, mode):
    p, q = MODELS[name]
    if (p, q) == (0, 0):
        phi, theta = 0.0, 0.0
    elif (p, q) == (1, 0):
        phi, theta = float(np.sum(d[1:] * d[:-1]) / np.sum(d[:-1] ** 2)), 0.0
    elif mode == "Sesuai file Excel":
        phi, theta = EXCEL_PARAMS[name]
    else:
        if (p, q) == (0, 1):
            f = lambda x: np.sum(run_filter(d, 0.0, x[0])[1][1:] ** 2)
            x0 = [0.0]
        else:
            f = lambda x: np.sum(run_filter(d, x[0], x[1])[1][1:] ** 2)
            x0 = [0.0, 0.0]
        r = minimize(f, x0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-6, "maxiter": 5000})
        phi, theta = (0.0, r.x[0]) if (p, q) == (0, 1) else (r.x[0], r.x[1])
    pred, e = run_filter(d, phi, theta)
    return {"name": name, "phi": phi, "theta": theta, "pred_d": pred, "e": e, "k": p + q + 1}


def evaluate(y, fits):
    d = np.diff(y)
    act = y[2:]                              # periode 3..N (82 obs)
    rows, preds = {}, {}
    for name, f in fits.items():
        pd_ = f["pred_d"][1:]
        res = d[1:] - pd_
        yhat = y[1:-1] + pd_
        n = len(res)
        sse = float(res @ res)
        rows[name] = {"SSE": sse, "MSE": sse / n, "RMSE": np.sqrt(sse / n),
                      "MAE": np.mean(np.abs(res)), "MAPE (%)": np.mean(np.abs((act - yhat) / act)) * 100,
                      "AIC": n * np.log(sse / n) + 2 * f["k"], "BIC": n * np.log(sse / n) + f["k"] * np.log(n)}
        preds[name] = (yhat, res)
    return pd.DataFrame(rows), preds


def ljung_box(res, lags, n_par):
    n = len(res)
    r = acf(res, lags)
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    dof = max(lags - n_par, 1)
    return q, dof, 1 - stats.chi2.cdf(q, dof)


def forecast(y, f, h, z=1.96):
    d = np.diff(y)
    phi, theta = f["phi"], f["theta"]
    dh, prev = [], d[-1]
    for i in range(h):
        nxt = phi * prev + (theta * f["e"][-1] if i == 0 else 0.0)
        dh.append(nxt)
        prev = nxt
    lvl = y[-1] + np.cumsum(dh)
    n = len(d) - 1
    sigma2 = np.sum(f["e"][1:] ** 2) / n
    psi = [1.0, phi + theta] + [0.0] * max(h - 2, 0)
    for j in range(2, h):
        psi[j] = phi * psi[j - 1]
    cum = np.cumsum(psi[:h])
    var = sigma2 * np.cumsum(cum ** 2)
    se = np.sqrt(var)
    return lvl, lvl - z * se, lvl + z * se


# ------------------------------------------------------------------ PLOT
def stem_plot(vals, bound, title):
    lags = np.arange(1, len(vals) + 1)
    fig = go.Figure()
    for l, v in zip(lags, vals):
        fig.add_trace(go.Scatter(x=[l, l], y=[0, v], mode="lines", line=dict(color="#1f77b4", width=2), showlegend=False))
    colors = ["#d62728" if abs(v) > bound else "#1f77b4" for v in vals]
    fig.add_trace(go.Scatter(x=lags, y=vals, mode="markers", marker=dict(color=colors, size=8),
                             name=title, hovertemplate="Lag %{x}<br>%{y:.4f}<extra></extra>"))
    for b in (bound, -bound):
        fig.add_hline(y=b, line_dash="dash", line_color="gray")
    fig.update_layout(title=title, xaxis_title="Lag", yaxis_title=title, height=380,
                      margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
    return fig


def fmt_p(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


# ------------------------------------------------------------------ SIDEBAR
st.sidebar.title("🚆 ARIMA KAI Jabodetabek")
up = st.sidebar.file_uploader("Upload file Excel (opsional)", type=["xlsx"])
src = up if up is not None else (DEFAULT_FILE if os.path.exists(DEFAULT_FILE) else None)
if src is None:
    st.error(f"File '{DEFAULT_FILE}' tidak ditemukan. Letakkan di folder yang sama dengan app.py atau upload lewat sidebar.")
    st.stop()
try:
    df = load_data(src)
except Exception as ex:
    st.error(f"Gagal membaca sheet 'Data Awal': {ex}")
    st.stop()

page = st.sidebar.radio("Menu", ["📊 Data Awal", "📈 Uji Stasioneritas", "🔍 Identifikasi (ACF/PACF)",
                                 "🧮 Estimasi & Evaluasi Model", "🔮 Peramalan"])
mode = st.sidebar.radio("Koefisien MA / ARMA", ["Sesuai file Excel", "Estimasi ulang (CSS)"],
                        help="ARIMA(1,1,0) selalu dihitung dari rumus φ = ΣΔtΔt-1 / ΣΔ²t-1. "
                             "Untuk model dengan komponen MA, pilih memakai koefisien di Excel atau estimasi ulang (CSS).")
st.sidebar.caption("Satuan: ribu penumpang per bulan")

y = df["Penumpang"].values
d = np.diff(y)
fits = {n: fit_model(d, n, mode) for n in MODELS}
metrics, preds = evaluate(y, fits)

# ------------------------------------------------------------------ HALAMAN 1
if page.startswith("📊"):
    st.title("Jumlah Penumpang Kereta Api Wilayah Jabodetabek (Ribu Orang)")
    st.caption(f"Periode {df['Tanggal'].min():%B %Y} – {df['Tanggal'].max():%B %Y} • {len(df)} observasi bulanan")
    idx_max, idx_min = df["Penumpang"].idxmax(), df["Penumpang"].idxmin()
    c = st.columns(5)
    c[0].metric("Jumlah Observasi", len(df))
    c[1].metric("Rata-rata", f"{y.mean():,.0f}")
    c[2].metric("Tertinggi", f"{y.max():,.0f}", f"{df.loc[idx_max, 'Bulan']} {df.loc[idx_max, 'Tahun']}", delta_color="off")
    c[3].metric("Terendah", f"{y.min():,.0f}", f"{df.loc[idx_min, 'Bulan']} {df.loc[idx_min, 'Tahun']}", delta_color="off")
    c[4].metric("Std. Deviasi", f"{y.std(ddof=1):,.0f}")

    fig = go.Figure(go.Scatter(x=df["Tanggal"], y=df["Penumpang"], mode="lines+markers", name="Penumpang",
                               line=dict(color="#1f77b4")))
    fig.update_layout(title="Time series penumpang bulanan", height=400, yaxis_title="Ribu orang",
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    yr = df.groupby("Tahun")["Penumpang"].sum().reset_index()
    f1 = go.Figure(go.Bar(x=yr["Tahun"].astype(str), y=yr["Penumpang"], marker_color="#2ca02c",
                          text=[f"{v:,.0f}" for v in yr["Penumpang"]], textposition="outside"))
    f1.update_layout(title="Total penumpang per tahun", height=380, margin=dict(l=10, r=10, t=50, b=10))
    c1.plotly_chart(f1, width="stretch")
    piv = df.pivot(index="Tahun", columns="Bulan_No", values="Penumpang")
    f2 = go.Figure(go.Heatmap(z=piv.values, x=[b[:3] for b in BULAN], y=piv.index.astype(str),
                              colorscale="YlGnBu", colorbar=dict(title="Ribu")))
    f2.update_layout(title="Heatmap tahun × bulan", height=380, margin=dict(l=10, r=10, t=50, b=10),
                     yaxis=dict(autorange="reversed"))
    c2.plotly_chart(f2, width="stretch")

    with st.expander("Statistik deskriptif per tahun"):
        st.dataframe(df.groupby("Tahun")["Penumpang"].agg(["count", "mean", "min", "max", "std"])
                     .rename(columns={"count": "Bulan", "mean": "Rata-rata", "min": "Min", "max": "Maks", "std": "Std"})
                     .style.format("{:,.1f}"), width="stretch")
    st.subheader("Tabel data")
    st.dataframe(df[["periode", "Tahun", "Bulan", "Penumpang"]].rename(columns={"periode": "Periode"}),
                 width="stretch", hide_index=True, height=350)
    st.download_button("⬇️ Unduh CSV", df[["periode", "Tahun", "Bulan", "Penumpang"]].to_csv(index=False).encode(),
                       "data_penumpang.csv", "text/csv")

# ------------------------------------------------------------------ HALAMAN 2
elif page.startswith("📈"):
    st.title("Uji Stasioneritas (Augmented Dickey-Fuller)")
    st.markdown("Pengujian dilakukan lewat regresi manual seperti pada sheet **ADF_Level** dan **ADF_Differencing_Pertama**. "
                "H₀: terdapat akar unit (data tidak stasioner). H₀ ditolak bila **t-Stat koefisien Yt-1 (atau ΔYt-1) < nilai kritis**.")
    d2 = np.diff(d)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=(
        "Data asli (Level)", "Differencing pertama (ΔYt)", "Differencing kedua (Δ²Yt)"), vertical_spacing=0.08)
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=y, line=dict(color="#1f77b4")), 1, 1)
    fig.add_trace(go.Scatter(x=df["Tanggal"][1:], y=d, line=dict(color="#ff7f0e")), 2, 1)
    fig.add_trace(go.Scatter(x=df["Tanggal"][2:], y=d2, line=dict(color="#2ca02c")), 3, 1)
    fig.update_layout(height=620, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    tab1, tab2 = st.tabs(["ADF Level (Data Asli)", "ADF Differencing Pertama"])
    for tab, fn, kind, lab, desc in [
        (tab1, adf_level, "Intercept + Trend", "Yt-1", "ΔYt = α + β·Yt-1 + γ·Trend + δ·ΔYt-1"),
        (tab2, adf_diff, "Intercept", "ΔYt-1", "Δ²Yt = α + β·ΔYt-1 + δ·Δ²Yt-1")]:
        with tab:
            coef, s = fn(y)
            st.latex(desc.replace("Δ²", r"\Delta^2 ").replace("Δ", r"\Delta ").replace("·", r"\cdot ")
                     .replace("Yt", "Y_t").replace("α", r"\alpha").replace("β", r"\beta")
                     .replace("γ", r"\gamma").replace("δ", r"\delta"))
            tstat = coef.loc[lab, "t-Stat"]
            crit = CRIT[kind]
            c = st.columns(4)
            c[0].metric(f"t-Stat {lab}", f"{tstat:.4f}")
            for col, (k, v) in zip(c[1:], crit.items()):
                col.metric(f"Kritis {k}", f"{v:.2f}")
            if tstat < crit["5%"]:
                st.success(f"t-Stat ({tstat:.4f}) < nilai kritis 5% ({crit['5%']}) → H₀ ditolak: data **STASIONER**.")
            else:
                st.warning(f"t-Stat ({tstat:.4f}) > nilai kritis 5% ({crit['5%']}) → H₀ diterima: data **TIDAK STASIONER**.")
            a, b = st.columns([1, 2])
            a.markdown("**Regression Statistics**")
            a.dataframe(pd.Series(s, name="Nilai").to_frame().style.format("{:,.6g}"), width="stretch")
            b.markdown("**Koefisien**")
            b.dataframe(coef.style.format({"Koefisien": "{:,.4f}", "Std. Error": "{:,.4f}",
                                           "t-Stat": "{:,.4f}", "P-value": fmt_p}), width="stretch")
            st.caption("P-value regresi di atas memakai distribusi-t biasa (sama seperti output Excel) dan hanya bersifat "
                       "indikatif; keputusan ADF memakai perbandingan t-Stat dengan nilai kritis Dickey-Fuller.")
    st.info("**Kesimpulan:** data asli tidak stasioner pada level, sehingga dilakukan differencing pertama (d = 1) "
            "yang menghasilkan data stasioner → model ARIMA(p,1,q).")

# ------------------------------------------------------------------ HALAMAN 3
elif page.startswith("🔍"):
    st.title("Identifikasi Model ARIMA (ACF & PACF)")
    nlag = st.slider("Jumlah lag", 12, 36, 24)
    nlag = min(nlag, len(d) // 2)
    bound = 1.96 / np.sqrt(len(d))
    a = acf(d, nlag)
    p = pacf_from_acf(acf(d, nlag))
    c = st.columns(3)
    c[0].metric("Jumlah data ΔYt", len(d))
    c[1].metric("Batas atas (+1.96/√n)", f"{bound:.4f}")
    c[2].metric("Batas bawah (−1.96/√n)", f"{-bound:.4f}")
    c1, c2 = st.columns(2)
    c1.plotly_chart(stem_plot(a, bound, "ACF"), width="stretch")
    c2.plotly_chart(stem_plot(p, bound, "PACF"), width="stretch")
    sig_a = [i + 1 for i, v in enumerate(a) if abs(v) > bound]
    sig_p = [i + 1 for i, v in enumerate(p) if abs(v) > bound]
    st.markdown(f"- Lag ACF signifikan (di luar batas): **{sig_a if sig_a else 'tidak ada'}**\n"
                f"- Lag PACF signifikan (di luar batas): **{sig_p if sig_p else 'tidak ada'}**")
    st.info("Tidak ada lag yang melewati batas signifikansi, sehingga ordo p dan q kecil. Diuji 4 kandidat model: "
            "ARIMA(0,1,0), ARIMA(1,1,0), ARIMA(0,1,1), dan ARIMA(1,1,1).")
    t1, t2 = st.columns([2, 1])
    tab = pd.DataFrame({"Lag": range(1, nlag + 1), "ACF": a, "PACF": p,
                        "Signifikan ACF": np.abs(a) > bound, "Signifikan PACF": np.abs(p) > bound})
    t1.subheader("Tabel ACF & PACF")
    t1.dataframe(tab.style.format({"ACF": "{:.4f}", "PACF": "{:.4f}"}), width="stretch",
                 hide_index=True, height=350)
    t2.subheader("Tabel Kandidat Model")
    t2.dataframe(pd.DataFrame([{"Kandidat Model": n, "p": v[0], "d": 1, "q": v[1]} for n, v in MODELS.items()]),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ HALAMAN 4
elif page.startswith("🧮"):
    st.title("Estimasi & Evaluasi Model ARIMA")
    st.subheader("Koefisien hasil estimasi")
    st.dataframe(pd.DataFrame([{"Model": n, "φ₁ (AR)": f["phi"], "θ₁ (MA)": f["theta"], "Jumlah parameter (k)": f["k"]}
                               for n, f in fits.items()]).style.format({"φ₁ (AR)": "{:.6f}", "θ₁ (MA)": "{:.6f}"}),
                 hide_index=True, width="stretch")
    st.caption("Persamaan: ΔYt = φ·ΔYt-1 + θ·e(t-1) + e(t). Prediksi level: Ŷt = Yt-1 + ΔŶt. "
               f"Evaluasi memakai {len(y) - 2} observasi (periode 3–{len(y)}). AIC = n·ln(SSE/n) + 2k; BIC = n·ln(SSE/n) + k·ln(n).")

    st.subheader("Perbandingan kriteria")
    st.dataframe(metrics.style.format("{:,.4f}").highlight_min(axis=1, color="#c6efce"), width="stretch")
    wins = metrics.idxmin(axis=0 if False else 1).value_counts()
    best_aic, best_bic = metrics.loc["AIC"].idxmin(), metrics.loc["BIC"].idxmin()
    best_rmse = metrics.loc["RMSE"].idxmin()
    c = st.columns(3)
    c[0].metric("AIC terkecil", best_aic)
    c[1].metric("BIC terkecil", best_bic)
    c[2].metric("RMSE terkecil", best_rmse)
    st.success(f"Model terbaik berdasarkan kriteria terbanyak: **{wins.index[0]}** "
               f"(terbaik pada {wins.iloc[0]} dari {len(metrics)} kriteria).")
    cm = st.selectbox("Kriteria untuk grafik", ["RMSE", "MAE", "MAPE (%)", "AIC", "BIC"])
    fb = go.Figure(go.Bar(x=metrics.columns, y=metrics.loc[cm], marker_color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"],
                          text=[f"{v:,.2f}" for v in metrics.loc[cm]], textposition="outside"))
    fb.update_layout(title=f"Perbandingan {cm}", height=360, margin=dict(l=10, r=10, t=50, b=10))
    lo, hi = metrics.loc[cm].min(), metrics.loc[cm].max()
    fb.update_yaxes(range=[lo - (hi - lo) * 1.5 - 1e-9, hi + (hi - lo) * 0.5 + 1e-9] if hi > lo else None)
    st.plotly_chart(fb, width="stretch")

    st.subheader("Aktual vs Prediksi")
    sel = st.multiselect("Model", list(MODELS), default=[best_aic])
    fa = go.Figure(go.Scatter(x=df["Tanggal"][2:], y=y[2:], name="Aktual", line=dict(color="black", width=2)))
    for n in sel:
        fa.add_trace(go.Scatter(x=df["Tanggal"][2:], y=preds[n][0], name=n, line=dict(dash="dot")))
    fa.update_layout(height=420, yaxis_title="Ribu orang", margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fa, width="stretch")

    st.subheader("Diagnostik residual")
    m = st.selectbox("Pilih model", list(MODELS), index=list(MODELS).index(best_aic))
    res = preds[m][1]
    r1, r2 = st.columns(2)
    fr = go.Figure(go.Bar(x=df["Tanggal"][2:], y=res, marker_color="#7f7f7f"))
    fr.update_layout(title=f"Residual {m}", height=330, margin=dict(l=10, r=10, t=50, b=10))
    r1.plotly_chart(fr, width="stretch")
    r2.plotly_chart(stem_plot(acf(res, 24), 1.96 / np.sqrt(len(res)), "ACF Residual"), width="stretch")
    q, dof, pv = ljung_box(res, 12, fits[m]["k"] - 1)
    st.write(f"**Ljung-Box (lag 12):** Q = {q:.3f}, df = {dof}, p-value = {pv:.4f} → "
             + ("residual **white noise** (tidak ada autokorelasi) ✅" if pv > 0.05
                else "masih ada autokorelasi pada residual ⚠️"))

    st.subheader("Tabel detail prediksi")
    det = pd.DataFrame({"Periode": df["periode"][2:].values, "Tahun": df["Tahun"][2:].values,
                        "Bulan": df["Bulan"][2:].values, "Aktual": y[2:], "Aktual ΔYt": d[1:]})
    for n in MODELS:
        det[f"Prediksi {n}"] = preds[n][0]
        det[f"Residual {n}"] = preds[n][1]
    st.dataframe(det.style.format({c: "{:,.2f}" for c in det.columns[3:]}), hide_index=True,
                 width="stretch", height=350)
    st.download_button("⬇️ Unduh hasil evaluasi (CSV)", det.to_csv(index=False).encode(), "evaluasi_arima.csv", "text/csv")

# ------------------------------------------------------------------ HALAMAN 5
else:
    st.title("Peramalan Jumlah Penumpang")
    c = st.columns(3)
    mname = c[0].selectbox("Model", list(MODELS), index=list(MODELS).index(metrics.loc["AIC"].idxmin()))
    h = c[1].slider("Horizon (bulan)", 1, 24, 12)
    lvl_ci = c[2].selectbox("Selang kepercayaan", [90, 95, 99], index=1)
    z = {90: 1.645, 95: 1.96, 99: 2.576}[lvl_ci]
    fc, lo, hi = forecast(y, fits[mname], h, z)
    fdates = pd.date_range(df["Tanggal"].iloc[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")
    show_hist = st.slider("Tampilkan histori (bulan terakhir)", 12, len(y), 36)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Tanggal"][-show_hist:], y=y[-show_hist:], name="Aktual", line=dict(color="black")))
    fig.add_trace(go.Scatter(x=fdates, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fdates, y=lo, fill="tonexty", fillcolor="rgba(31,119,180,0.2)", line=dict(width=0),
                             name=f"Selang {lvl_ci}%"))
    fig.add_trace(go.Scatter(x=[df["Tanggal"].iloc[-1], *fdates], y=[y[-1], *fc], name="Ramalan",
                             line=dict(color="#1f77b4", dash="dash"), mode="lines+markers"))
    fig.update_layout(title=f"Ramalan {h} bulan ke depan – {mname}", height=450, yaxis_title="Ribu orang",
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")
    out = pd.DataFrame({"Tahun": fdates.year, "Bulan": [BULAN[m - 1] for m in fdates.month],
                        "Ramalan": fc, f"Batas Bawah {lvl_ci}%": lo, f"Batas Atas {lvl_ci}%": hi})
    st.dataframe(out.style.format({c: "{:,.0f}" for c in out.columns[2:]}), hide_index=True, width="stretch")
    st.download_button("⬇️ Unduh ramalan (CSV)", out.to_csv(index=False).encode(), "ramalan.csv", "text/csv")
    st.caption("Catatan: model ARIMA tanpa komponen musiman cenderung menghasilkan ramalan yang mendatar. "
               "Selang kepercayaan melebar seiring bertambahnya horizon.")

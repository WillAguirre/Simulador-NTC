import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================================
# Config
# ==========================================================
st.set_page_config(page_title="Simulador NTC ",layout="wide")

st.title("🌡️ Simulador NTC")
st.caption("Explora el impacto de Rref, Vcc y parámetros del NTC sobre las curvas y la resolución térmica.")

# ==========================================================
# Sidebar - Controles
# ==========================================================
with st.sidebar:
    st.header("Parámetros eléctricos")
    r_ref = st.number_input("Resistencia de referencia Rref (Ω)", min_value=100.0, max_value=1_000_000.0, value=10_000.0, step=100.0, format="%.1f")
    vcc = st.number_input("Voltaje de entrada Vcc (V)", min_value=0.5, max_value=12.0, value=3.3, step=0.1, format="%.2f")
    vref_adc = st.number_input("Referencia ADC Vref (V)", min_value=0.5, max_value=12.0, value=3.3, step=0.1, format="%.2f")
    adc_bits = st.selectbox("Resolución ADC (bits)", options=[10, 12, 14, 16], index=1)

    st.header("Parámetros NTC (modelo Beta)")
    r25 = st.number_input("R25 (Ω) @ 25°C", min_value=100.0, max_value=1_000_000.0, value=10_000.0, step=100.0, format="%.1f")
    beta = st.number_input("Beta β (K)", min_value=1000.0, max_value=6000.0, value=3950.0, step=10.0, format="%.1f")

    st.header("Rango de temperatura")
    t_min = st.number_input("T mínima (°C)", min_value=-55.0, max_value=200.0, value=0.0, step=1.0)
    t_max = st.number_input("T máxima (°C)", min_value=-55.0, max_value=250.0, value=100.0, step=1.0)
    n_points = st.slider("Cantidad de puntos", min_value=100, max_value=5000, value=800, step=100)

    ntc_to_gnd = st.toggle(
        "Topología: NTC a GND",
        value=True,
        help="ON: Vcc—Rref—Vout—NTC—GND | OFF: Vcc—NTC—Vout—Rref—GND"
    )

if t_max <= t_min:
    st.error("T máxima debe ser mayor que T mínima.")
    st.stop()

# ==========================================================
# Modelo
# ==========================================================
def ntc_resistance_beta(T_c, R25, beta):
    """R(T) para NTC usando modelo Beta."""
    T_k = T_c + 273.15
    T0 = 25.0 + 273.15
    return R25 * np.exp(beta * (1.0 / T_k - 1.0 / T0))

def divider_vout(R_ntc, R_ref, Vcc, ntc_to_gnd=True):
    if ntc_to_gnd:
        # Vcc -- Rref -- Vout -- NTC -- GND
        return Vcc * (R_ntc / (R_ref + R_ntc))
    else:
        # Vcc -- NTC -- Vout -- Rref -- GND
        return Vcc * (R_ref / (R_ref + R_ntc))

def adc_code_from_v(v, vref, bits):
    fs = (2**bits) - 1
    code = np.round((v / vref) * fs)
    return np.clip(code, 0, fs).astype(int)

# Simulación
T = np.linspace(t_min, t_max, n_points)
R_ntc = ntc_resistance_beta(T, r25, beta)

Vout = divider_vout(R_ntc, r_ref, vcc, ntc_to_gnd=ntc_to_gnd)
adc_code = adc_code_from_v(Vout, vref_adc, adc_bits)

lsb_v = vref_adc / ((2**adc_bits) - 1)         # V/LSB
adc_mV = (adc_code * lsb_v) * 1000.0           # mV cuantizados
Vout_mV = Vout * 1000.0                         # mV ideal

# Sensibilidad y resolución térmica
dVdT = np.gradient(Vout, T)                     # V/°C
eps = 1e-12
res_deg_per_lsb = lsb_v / np.maximum(np.abs(dVdT), eps)  # °C/LSB
sens_lsb_per_deg = np.maximum(np.abs(dVdT), eps) / lsb_v # LSB/°C

res_minT = float(res_deg_per_lsb[0])
res_maxT = float(res_deg_per_lsb[-1])

# ==========================================================
# Recuadros principales (arriba)
# ==========================================================
st.markdown("### Indicadores clave")
adc_mV_min = float(adc_mV.min())
adc_mV_max = float(adc_mV.max())
span_mV = adc_mV_max - adc_mV_min

k1, k2, k3, k4 = st.columns(4)
k1.metric("LSB (mV/LSB)", f"{lsb_v*1000:.4f}")
k2.metric("Resolución en Tmin (°C/LSB)", f"{res_minT:.4f}")
k3.metric("Resolución en Tmax (°C/LSB)", f"{res_maxT:.4f}")
k4.metric("Rango usado (mV)", f"{adc_mV_min:.2f} → {adc_mV_max:.2f}", delta=f"Span: {span_mV:.2f} mV")

# ==========================================================
# Gráfica 1 (arriba): R_NTC vs T (sin escala log)
# ==========================================================
fig_r = go.Figure()
fig_r.add_trace(go.Scatter(
    x=T, y=R_ntc, mode="lines", name="R_NTC (Ω)",
    line=dict(width=3, color="#1565C0")
))
fig_r.update_layout(
    title="Curva NTC: Resistencia vs Temperatura",
    xaxis_title="Temperatura (°C)",
    yaxis_title="Resistencia (Ω)",
    template="plotly_white",
    height=900
)
st.plotly_chart(fig_r, use_container_width=True)

# ==========================================================
# Gráfica 2 (debajo): Vout/ADC vs T
# ==========================================================
fig_v = go.Figure()

fig_v.add_trace(go.Scatter(
    x=T, y=Vout_mV, mode="lines", name="Vout ideal (mV)",
    line=dict(width=3, color="#00897B")
))

fig_v.add_trace(go.Scatter(
    x=T, y=adc_mV, mode="lines", name="ADC cuantizado (mV)",
    line=dict(width=2, dash="dot", color="#F4511E")
))

fig_v.update_layout(
    title="Salida eléctrica y lectura ADC (mV)",
    template="plotly_white",
    height=750
)
fig_v.update_xaxes(title_text="Temperatura (°C)")
fig_v.update_yaxes(title_text="Voltaje (mV)")
st.plotly_chart(fig_v, use_container_width=True)

# ==========================================================
# Gráfica 3 (debajo): Resolución térmica
# ==========================================================
fig_res = go.Figure()
fig_res.add_trace(go.Scatter(
    x=T, y=res_deg_per_lsb, mode="lines",
    name="Resolución térmica (°C/LSB)",
    line=dict(width=3, color="#D81B60")
))
fig_res.add_trace(go.Scatter(
    x=[T[0], T[-1]],
    y=[res_deg_per_lsb[0], res_deg_per_lsb[-1]],
    mode="markers+text",
    text=[f"Tmin: {res_deg_per_lsb[0]:.4f} °C/LSB", f"Tmax: {res_deg_per_lsb[-1]:.4f} °C/LSB"],
    textposition="top center",
    marker=dict(size=10, color="#111111"),
    name="Extremos"
))
fig_res.update_layout(
    title="Resolución térmica del sistema",
    xaxis_title="Temperatura (°C)",
    yaxis_title="°C por LSB (menor es mejor)",
    template="plotly_white",
    height=900
)
st.plotly_chart(fig_res, use_container_width=True)

# ==========================================================
# Tabla de datos
# ==========================================================
with st.expander("Ver tabla de datos"):
    df = pd.DataFrame({
        "T_C": T,
        "R_ntc_ohm": R_ntc,
        "Vout_mV_ideal": Vout_mV,
        "ADC_code": adc_code,
        "ADC_mV_quantized": adc_mV,
        "sens_LSB_per_C": sens_lsb_per_deg,
        "res_C_per_LSB": res_deg_per_lsb
    })
    st.dataframe(df, use_container_width=True)
    st.download_button(
        label="Descargar CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="simulacion_ntc_adc.csv",
        mime="text/csv"
    )
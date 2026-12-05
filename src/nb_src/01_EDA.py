# %% [markdown]
# # 01 · Análisis exploratorio de datos (EDA)
# **Proyecto:** Evaluación de riesgo crediticio · **Grupo 5:** García Copa Nelson Daniel
#
# **Dataset:** *Default of Credit Card Clients* — UCI Machine Learning Repository (Yeh, 2009),
# DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H). 30.000 clientes de tarjetas de crédito de un banco de Taiwán
# (abril–septiembre de 2005), con su límite de crédito, datos demográficos, historial de pagos de 6 meses,
# montos facturados, montos pagados y si incurrieron en **incumplimiento (default) el mes siguiente**.
#
# Objetivos de este notebook:
# 1. Describir la estructura, tipos de datos y calidad del dataset.
# 2. Analizar distribuciones, desbalance de clases y relaciones con el incumplimiento.
# 3. Identificar los problemas que el preprocesamiento debe resolver.

# %%
import sys
sys.path.append("..")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.common import RAW, C_GOOD, C_BAD, setup_plots, save_fig, save_results

setup_plots()
pd.set_option("display.max_columns", 40)
df = pd.read_excel(RAW, header=1, engine="xlrd")
df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": "DEFAULT"})
print("Dimensiones:", df.shape)
df.head()

# %% [markdown]
# ## 1. Diccionario de variables
# | Variable | Tipo | Descripción |
# |---|---|---|
# | `ID` | identificador | Identificador del cliente (se descarta) |
# | `LIMIT_BAL` | numérica | Crédito otorgado en NT$ (incluye crédito familiar/suplementario). *Proxy de ingresos y solvencia* |
# | `SEX` | categórica | 1 = masculino, 2 = femenino |
# | `EDUCATION` | categórica | 1 = posgrado, 2 = universidad, 3 = secundaria, 4 = otros (0, 5, 6 **no documentados**) |
# | `MARRIAGE` | categórica | 1 = casado, 2 = soltero, 3 = otros (0 **no documentado**) |
# | `AGE` | numérica | Edad en años |
# | `PAY_1`…`PAY_6` | ordinal / categórica | Estado de pago sep→abr: -2 sin consumo, -1 pagado completo, 0 crédito rotativo (pago mínimo), 1…9 meses de atraso. *Historial crediticio* |
# | `BILL_AMT1`…`BILL_AMT6` | numérica | Monto facturado sep→abr (NT$). *Endeudamiento* |
# | `PAY_AMT1`…`PAY_AMT6` | numérica | Monto pagado sep→abr (NT$). *Capacidad de pago* |
# | `DEFAULT` | objetivo (binaria) | 1 = incumplió el pago del mes siguiente |
#
# El dataset cumple los requisitos del proyecto: **30.000 registros**, **25 columnas**, **3 categóricas nominales**
# (SEX, EDUCATION, MARRIAGE) + 6 ordinales (PAY_x), y **14 numéricas continuas** (LIMIT_BAL, AGE, BILL_AMT×6, PAY_AMT×6).

# %%
df.info()

# %%
df.describe().T.round(1)

# %% [markdown]
# ## 2. Calidad de los datos

# %%
nulls = df.isna().sum().sum()
dups_full = df.duplicated().sum()
dups_noid = df.drop(columns="ID").duplicated().sum()
print(f"Valores nulos explícitos: {nulls}")
print(f"Filas duplicadas (con ID): {dups_full} | duplicadas ignorando ID: {dups_noid}")
for c in ["SEX", "EDUCATION", "MARRIAGE"]:
    print(c, df[c].value_counts().sort_index().to_dict())
undoc_edu = df["EDUCATION"].isin([0, 5, 6]).sum()
undoc_mar = (df["MARRIAGE"] == 0).sum()
print(f"\nCódigos no documentados -> EDUCATION: {undoc_edu}, MARRIAGE: {undoc_mar}")
print("Facturas negativas (saldo a favor):", (df.filter(like="BILL_AMT") < 0).any(axis=1).sum(), "clientes")

# %% [markdown]
# **Hallazgos de calidad:**
# - No hay nulos explícitos, pero sí **valores faltantes codificados**: 345 registros con `EDUCATION` ∈ {0, 5, 6} y
#   54 con `MARRIAGE` = 0, que no figuran en la documentación. Se tratarán como nulos en el preprocesamiento.
# - **35 registros duplicados** al ignorar el `ID` (mismo perfil exacto): se eliminarán.
# - Hay facturas negativas (pagos en exceso): son válidas (saldo a favor) y se mantienen.
# - Las variables monetarias tienen escalas muy distintas y fuerte asimetría → requieren **escalado** y, para GMM, transformación logarítmica.

# %% [markdown]
# ## 3. Variable objetivo: desbalance de clases

# %%
counts = df["DEFAULT"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5.5, 3.6))
bars = ax.bar(["Cumple (0)", "Incumple (1)"], counts.values, color=[C_GOOD, C_BAD])
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 300, f"{v:,}\n({v / len(df):.1%})", ha="center")
ax.set_ylabel("Clientes")
ax.set_title("Distribución de la variable objetivo")
ax.set_ylim(0, counts.max() * 1.18)
save_fig(fig, "01_target")
plt.show()

# %% [markdown]
# El 22,1 % de los clientes incumple. Es un **desbalance moderado (≈ 3,5 : 1)**: el accuracy no es suficiente
# (un modelo que siempre dice "cumple" obtiene 77,9 %), por lo que se priorizarán **recall, F1 y ROC-AUC**.

# %% [markdown]
# ## 4. Distribuciones de variables numéricas

# %%
num_cols = ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, c in zip(axes, num_cols):
    for lab, col in [(0, C_GOOD), (1, C_BAD)]:
        data = df.loc[df.DEFAULT == lab, c]
        if c.startswith(("BILL", "PAY_AMT")):
            data = np.sign(data) * np.log1p(np.abs(data))
        ax.hist(data, bins=40, alpha=0.55, color=col, density=True, label="Incumple" if lab else "Cumple")
    ax.set_title(c + (" (log)" if c.startswith(("BILL", "PAY_AMT")) else ""))
axes[0].legend()
fig.suptitle("Distribución por clase de variables numéricas clave", y=1.03, fontweight="bold")
save_fig(fig, "01_distribuciones")
plt.show()

# %%
print("Asimetría (skewness) de variables monetarias:")
print(df[["LIMIT_BAL"] + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]].skew().round(2).to_string())

# %% [markdown]
# Las variables monetarias son muy asimétricas a la derecha (skewness de 2 a 30). Los clientes que incumplen
# se concentran en **límites de crédito bajos** y **pagos pequeños**, lo que es coherente con una menor capacidad de pago.

# %% [markdown]
# ## 5. Variables categóricas vs. tasa de incumplimiento

# %%
maps = {
    "SEX": {1: "Masculino", 2: "Femenino"},
    "EDUCATION": {1: "Posgrado", 2: "Universidad", 3: "Secundaria", 4: "Otros", 0: "No doc.", 5: "No doc.", 6: "No doc."},
    "MARRIAGE": {1: "Casado", 2: "Soltero", 3: "Otros", 0: "No doc."},
}
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, (c, m) in zip(axes, maps.items()):
    rate = df.assign(cat=df[c].map(m)).groupby("cat")["DEFAULT"].agg(["mean", "size"]).sort_values("mean")
    ax.barh(rate.index, rate["mean"], color=C_BAD, alpha=0.8)
    for i, (mval, n) in enumerate(zip(rate["mean"], rate["size"])):
        ax.text(mval + 0.004, i, f"{mval:.1%} (n={n:,})", va="center", fontsize=9)
    ax.axvline(df.DEFAULT.mean(), ls="--", color="k", lw=1)
    ax.set_title(f"Tasa de incumplimiento por {c}")
    ax.set_xlim(0, 0.36)
save_fig(fig, "01_categoricas")
plt.show()

# %% [markdown]
# ## 6. Historial de pagos (PAY_1) — la señal más fuerte

# %%
tab = df.groupby("PAY_1")["DEFAULT"].agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.bar(tab.index.astype(str), tab["mean"], color=[C_GOOD if i <= 0 else C_BAD for i in tab.index])
for x, (mv, n) in zip(range(len(tab)), tab.values):
    ax.text(x, mv + 0.015, f"n={int(n)}", ha="center", fontsize=8)
ax.set_xlabel("Estado de pago en septiembre (PAY_1): -2 sin uso · -1 pagó todo · 0 pago mínimo · k = meses de atraso")
ax.set_ylabel("Tasa de incumplimiento")
ax.set_title("Incumplimiento según el estado de pago más reciente")
save_fig(fig, "01_pay1")
plt.show()

# %% [markdown]
# Con **2 o más meses de atraso** en el último mes, la tasa de incumplimiento supera el 50 %; los clientes al día
# (≤ 0) rondan el 12–17 %. El historial de pagos será casi con certeza la variable más importante del árbol.

# %% [markdown]
# ## 7. Correlaciones

# %%
corr = df.drop(columns="ID").corr()
fig, ax = plt.subplots(figsize=(13, 10))
sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": 0.7},
            annot=False, linewidths=0.3)
ax.set_title("Matriz de correlación de Pearson")
save_fig(fig, "01_correlacion")
plt.show()

# %%
target_corr = corr["DEFAULT"].drop("DEFAULT").sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(target_corr.index, target_corr.values, color=[C_BAD if v > 0 else C_GOOD for v in target_corr.values])
ax.set_title("Correlación de cada variable con DEFAULT")
ax.axvline(0, color="k", lw=0.8)
save_fig(fig, "01_corr_target")
plt.show()
print("Correlación media entre BILL_AMT1..6:",
      round(corr.loc[[f"BILL_AMT{i}" for i in range(1, 7)], [f"BILL_AMT{i}" for i in range(1, 7)]].values[np.triu_indices(6, 1)].mean(), 3))

# %% [markdown]
# **Conclusiones del EDA**
# - Las variables `PAY_x` (historial) tienen la correlación positiva más alta con el incumplimiento (0,19–0,32);
#   `LIMIT_BAL` y los montos pagados se correlacionan negativamente (más capacidad → menos riesgo).
# - Los `BILL_AMT` están fuertemente correlacionados entre sí (≈ 0,9): hay **multicolinealidad**, que motiva crear
#   variables resumen (promedio de deuda, utilización y ratio de pago) para el modelado y el clustering.
# - El dataset no incluye ingresos directos; se usa `LIMIT_BAL` como proxy de capacidad crediticia (el banco lo asigna
#   evaluando ingresos), lo cual se documenta como **limitación**.

# %%
save_results("eda", {
    "n_registros": int(len(df)), "n_columnas": int(df.shape[1]),
    "nulos_explicitos": int(nulls), "duplicados_sin_id": int(dups_noid),
    "education_no_documentado": int(undoc_edu), "marriage_no_documentado": int(undoc_mar),
    "tasa_default": float(df.DEFAULT.mean()),
    "corr_target": target_corr.round(4).to_dict(),
})

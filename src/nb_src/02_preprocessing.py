# %% [markdown]
# # 02 · Preprocesamiento
# Transforma el dataset crudo en conjuntos listos para los tres enfoques. Pasos:
# 1. Limpieza: renombrado, eliminación de `ID` y de duplicados.
# 2. Tratamiento de **valores faltantes codificados** (`EDUCATION` 0/5/6, `MARRIAGE` 0) → `NaN` → imputación por moda (ajustada solo con entrenamiento).
# 3. **Ingeniería de variables** alineada al escenario: endeudamiento, capacidad de pago e historial.
# 4. **Codificación** one-hot de las variables categóricas nominales.
# 5. División estratificada **80/20** entrenamiento/prueba.
# 6. **Estandarización** (z-score) ajustada solo con entrenamiento, para evitar fuga de información.

# %%
import sys
sys.path.append("..")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.common import RAW, PROCESSED, SEED, C_GOOD, C_BAD, setup_plots, save_fig, save_results

setup_plots()
PROCESSED.mkdir(parents=True, exist_ok=True)
df = pd.read_excel(RAW, header=1, engine="xlrd")
df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": "DEFAULT"})
n0 = len(df)

# %% [markdown]
# ## 1. Limpieza: identificador y duplicados

# %%
df = df.drop(columns="ID")
dup = df.duplicated().sum()
df = df.drop_duplicates().reset_index(drop=True)
print(f"Duplicados eliminados: {dup} -> registros: {n0} -> {len(df)}")

# %% [markdown]
# ## 2. Valores faltantes
# Los códigos no documentados se convierten explícitamente a `NaN`; así el tratamiento de faltantes queda trazable.

# %%
df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3, 4]))
df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2, 3]))
missing = df.isna().sum()
missing = missing[missing > 0]
print("Valores faltantes tras recodificar:\n", missing.to_string())
print("Tasa de incumplimiento en filas con faltantes:", round(df[df.isna().any(axis=1)].DEFAULT.mean(), 3))

# %% [markdown]
# Los faltantes representan solo el **1,3 %** de los registros. Eliminar filas haría perder información, así que se
# imputa con la **moda** (categoría más frecuente). Para que no haya fuga de información, la moda se calcula **solo con el conjunto de entrenamiento**.

# %% [markdown]
# ## 3. Ingeniería de variables
# Variables derivadas que traducen las columnas del banco a los conceptos del escenario:
#
# | Variable | Fórmula | Concepto |
# |---|---|---|
# | `AVG_BILL` | media(BILL_AMT1..6) | Endeudamiento medio |
# | `UTIL_RATIO` | AVG_BILL / LIMIT_BAL | Utilización del crédito (endeudamiento relativo) |
# | `AVG_PAY_AMT` | media(PAY_AMT1..6) | Pago medio mensual |
# | `PAY_RATIO` | Σ PAY_AMT1..5 / Σ max(BILL_AMT2..6, 0) | Capacidad de pago: fracción de la deuda que efectivamente paga |
# | `MAX_DELAY` | max(PAY_1..6, 0) | Peor atraso del historial (meses) |
# | `N_DELAYS` | #{PAY_i > 0} | Número de meses con atraso |
#
# Nota: `PAY_AMT1` (pagado en septiembre) cancela la factura de agosto (`BILL_AMT2`); por eso el ratio empareja
# PAY_AMT*k* con BILL_AMT*k+1*.

# %%
bill = df[[f"BILL_AMT{i}" for i in range(1, 7)]]
pay_amt = df[[f"PAY_AMT{i}" for i in range(1, 7)]]
pay_st = df[[f"PAY_{i}" for i in range(1, 7)]]

df["AVG_BILL"] = bill.mean(axis=1)
df["UTIL_RATIO"] = (df["AVG_BILL"] / df["LIMIT_BAL"]).clip(-1, 3)
df["AVG_PAY_AMT"] = pay_amt.mean(axis=1)
owed = df[[f"BILL_AMT{i}" for i in range(2, 7)]].clip(lower=0).sum(axis=1)
paid = df[[f"PAY_AMT{i}" for i in range(1, 6)]].sum(axis=1)
df["PAY_RATIO"] = np.where(owed > 0, paid / owed.replace(0, np.nan), 1.0).clip(0, 2)
df["MAX_DELAY"] = pay_st.max(axis=1).clip(lower=0)
df["N_DELAYS"] = (pay_st > 0).sum(axis=1)

eng = ["AVG_BILL", "UTIL_RATIO", "AVG_PAY_AMT", "PAY_RATIO", "MAX_DELAY", "N_DELAYS"]
df[eng + ["DEFAULT"]].groupby("DEFAULT").mean().T.round(3)

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, c in zip(axes, ["UTIL_RATIO", "PAY_RATIO", "N_DELAYS"]):
    for lab, col in [(0, C_GOOD), (1, C_BAD)]:
        ax.hist(df.loc[df.DEFAULT == lab, c], bins=30, alpha=0.55, density=True, color=col,
                label="Incumple" if lab else "Cumple")
    ax.set_title(c)
axes[0].legend()
fig.suptitle("Variables derivadas por clase", fontweight="bold", y=1.03)
save_fig(fig, "02_variables_derivadas")
plt.show()

# %% [markdown]
# Los incumplidores muestran **mayor utilización**, **menor ratio de pago** y **más meses de atraso**: las variables
# derivadas capturan bien los cuatro factores del escenario (ingresos≈límite, endeudamiento, historial y capacidad de pago).

# %% [markdown]
# ## 4. Dataset limpio (decodificado) para análisis e interpretación

# %%
labels = {
    "SEX": {1: "Masculino", 2: "Femenino"},
    "EDUCATION": {1: "Posgrado", 2: "Universidad", 3: "Secundaria", 4: "Otros"},
    "MARRIAGE": {1: "Casado", 2: "Soltero", 3: "Otros"},
}
for c, m in labels.items():
    df[c] = df[c].map(m)          # NaN se conserva hasta la imputación
cat_cols = list(labels)

# %% [markdown]
# ## 5. División estratificada entrenamiento / prueba (80/20)

# %%
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["DEFAULT"], random_state=SEED)
print("Train:", train_df.shape, "tasa default", round(train_df.DEFAULT.mean(), 4))
print("Test :", test_df.shape, "tasa default", round(test_df.DEFAULT.mean(), 4))

# Imputación por moda ajustada con entrenamiento
modes = {c: train_df[c].mode()[0] for c in cat_cols}
print("Modas de entrenamiento:", modes)
train_df = train_df.fillna(modes)
test_df = test_df.fillna(modes)
assert train_df.isna().sum().sum() == 0 and test_df.isna().sum().sum() == 0

# %% [markdown]
# ## 6. Codificación one-hot
# Se usa one-hot (sin eliminar categoría de referencia) porque el árbol de decisión no sufre multicolinealidad y
# así cada regla es directamente legible (p. ej. `EDUCATION_Posgrado <= 0.5`). Las variables `PAY_x` se conservan
# como ordinales numéricas porque su orden (más atraso = más riesgo) es informativo.

# %%
def encode(d):
    return pd.get_dummies(d, columns=cat_cols, dtype=int)

X_train = encode(train_df.drop(columns="DEFAULT"))
X_test = encode(test_df.drop(columns="DEFAULT")).reindex(columns=X_train.columns, fill_value=0)
y_train, y_test = train_df["DEFAULT"], test_df["DEFAULT"]
print("Variables tras codificación:", X_train.shape[1])
print(list(X_train.columns))

# %% [markdown]
# ## 7. Estandarización
# z = (x − μ) / σ con μ y σ calculados en entrenamiento. Necesaria para GMM (basado en distancias de Mahalanobis /
# covarianzas) y para la red neuronal del DQN. El árbol de decisión no la necesita (es invariante a transformaciones monótonas).

# %%
prefixes = tuple(f"{cat}_" for cat in cat_cols)
onehot = [c for c in X_train.columns if c.startswith(prefixes)]
num = [c for c in X_train.columns if c not in onehot]
scaler = StandardScaler().fit(X_train[num])
X_train_s, X_test_s = X_train.copy(), X_test.copy()
X_train_s[num] = scaler.transform(X_train[num])
X_test_s[num] = scaler.transform(X_test[num])
X_train_s[num].describe().loc[["mean", "std"]].round(2)

# %% [markdown]
# ## 8. Exportación

# %%
full_clean = pd.concat([train_df.assign(SPLIT="train"), test_df.assign(SPLIT="test")])
full_clean.to_csv(PROCESSED / "credit_clean.csv", index_label="ROW")
X_train.to_csv(PROCESSED / "X_train.csv", index_label="ROW")
X_test.to_csv(PROCESSED / "X_test.csv", index_label="ROW")
X_train_s.to_csv(PROCESSED / "X_train_scaled.csv", index_label="ROW")
X_test_s.to_csv(PROCESSED / "X_test_scaled.csv", index_label="ROW")
y_train.to_csv(PROCESSED / "y_train.csv", index_label="ROW")
y_test.to_csv(PROCESSED / "y_test.csv", index_label="ROW")
for f in sorted(PROCESSED.glob("*.csv")):
    print(f"{f.name:22s} {f.stat().st_size / 1e6:6.2f} MB")

save_results("preprocessing", {
    "registros_iniciales": n0, "duplicados_eliminados": int(dup), "registros_finales": int(len(df)),
    "faltantes": {k: int(v) for k, v in missing.items()}, "modas_imputacion": modes,
    "n_train": int(len(X_train)), "n_test": int(len(X_test)), "n_features": int(X_train.shape[1]),
    "features": list(X_train.columns), "variables_derivadas": eng,
})

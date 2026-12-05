# %% [markdown]
# # 04 · Aprendizaje no supervisado — Gaussian Mixture Models (GMM)
# **Tarea:** identificar perfiles financieros de clientes mediante agrupaciones probabilísticas, sin usar la etiqueta
# `DEFAULT` para entrenar (solo se usa *a posteriori* para interpretar los grupos).
#
# **Fundamento.** Un GMM supone que los datos provienen de una mezcla de $K$ distribuciones normales multivariadas:
#
# $$p(\mathbf{x}) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k), \qquad \sum_k \pi_k = 1$$
#
# Los parámetros se estiman maximizando la log-verosimilitud $\ell(\theta) = \sum_i \log \sum_k \pi_k \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$
# con el algoritmo **EM**:
# - **Paso E** — responsabilidades (probabilidad de pertenencia):
#   $\gamma_{ik} = \dfrac{\pi_k \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}{\sum_j \pi_j \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)}$
# - **Paso M** — $N_k = \sum_i \gamma_{ik}$, $\;\pi_k = N_k / N$, $\;\boldsymbol{\mu}_k = \frac{1}{N_k}\sum_i \gamma_{ik}\mathbf{x}_i$,
#   $\;\boldsymbol{\Sigma}_k = \frac{1}{N_k}\sum_i \gamma_{ik}(\mathbf{x}_i-\boldsymbol{\mu}_k)(\mathbf{x}_i-\boldsymbol{\mu}_k)^\top$
#
# A diferencia de K-Means (asignación dura y grupos esféricos), GMM da una **asignación blanda** $\gamma_{ik}$ y permite
# grupos elípticos con correlaciones. El número de componentes se elige con
# $\text{BIC} = -2\ell + p \ln N$ (penaliza el número de parámetros $p$).

# %%
import sys
sys.path.append("..")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Ellipse
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from src.common import PROCESSED, SEED, C_BAD, C_NEUTRAL, CLUSTER_PALETTE, setup_plots, save_fig, save_results

setup_plots()
df = pd.read_csv(PROCESSED / "credit_clean.csv", index_col="ROW")
print(df.shape)

# %% [markdown]
# ## 1. Selección y transformación de variables
# Se describe el **perfil financiero** con 7 variables continuas que cubren los cuatro factores del escenario.
# Las variables monetarias se transforman con logaritmo porque GMM asume componentes gaussianas y estas variables son
# muy asimétricas (skewness hasta 30). Las variables demográficas categóricas y la etiqueta `DEFAULT` **no** se usan.
#
# | Variable | Factor |
# |---|---|
# | `LOG_LIMIT` = log(1 + LIMIT_BAL) | Ingresos / solvencia (proxy) |
# | `AGE` | Ciclo de vida |
# | `LOG_AVG_BILL` = signo·log(1 + \|AVG_BILL\|) | Endeudamiento absoluto |
# | `UTIL_RATIO` | Endeudamiento relativo |
# | `LOG_AVG_PAY` = log(1 + AVG_PAY_AMT) | Capacidad de pago absoluta |
# | `PAY_RATIO` | Capacidad de pago relativa |
# | `AVG_PAY_STATUS` = media(PAY_1..6) | Historial crediticio |

# %%
slog = lambda s: np.sign(s) * np.log1p(np.abs(s))
F = pd.DataFrame({
    "LOG_LIMIT": np.log1p(df.LIMIT_BAL), "AGE": df.AGE,
    "LOG_AVG_BILL": slog(df.AVG_BILL), "UTIL_RATIO": df.UTIL_RATIO,
    "LOG_AVG_PAY": np.log1p(df.AVG_PAY_AMT), "PAY_RATIO": df.PAY_RATIO,
    "AVG_PAY_STATUS": df[[f"PAY_{i}" for i in range(1, 7)]].mean(axis=1),
}, index=df.index)
X = StandardScaler().fit_transform(F)
print("Asimetría antes/después del log:")
print(pd.DataFrame({"original": [df.LIMIT_BAL.skew(), df.AVG_BILL.skew(), df.AVG_PAY_AMT.skew()],
                    "log": [F.LOG_LIMIT.skew(), F.LOG_AVG_BILL.skew(), F.LOG_AVG_PAY.skew()]},
                   index=["LIMIT_BAL", "AVG_BILL", "AVG_PAY_AMT"]).round(2))

# %% [markdown]
# ## 2. Elección del número de componentes y del tipo de covarianza
# ### 2.1 Problema detectado: componentes degeneradas
# El dataset tiene **masas puntuales**: 840 clientes inactivos (deuda media = 0) y 4.267 con `PAY_RATIO` exactamente
# en 0, 1 o 2. Con covarianza sin regularizar, EM crea componentes de varianza casi nula sobre esos puntos: la
# verosimilitud crece sin límite y el BIC disminuye indefinidamente con K, sin un mínimo útil.
# Se usa `reg_covar = 0.05`, que suma 0,05 a la diagonal de cada $\boldsymbol{\Sigma}_k$ (en unidades estandarizadas) e impide ese colapso.

# %%
rng = np.random.default_rng(SEED)
sil_idx = rng.choice(len(X), 6000, replace=False)      # silhouette es O(n²): se estima sobre una muestra
rows = []
for reg in [1e-6, 0.05]:
    for cov in ["full", "diag", "tied", "spherical"]:
        if reg == 1e-6 and cov != "full":
            continue
        for k in range(1, 11):
            g = GaussianMixture(k, covariance_type=cov, reg_covar=reg, n_init=3, random_state=SEED).fit(X)
            lab = g.predict(X)
            rows.append({"reg_covar": reg, "cov": cov, "k": k, "bic": g.bic(X), "aic": g.aic(X),
                         "silhouette": silhouette_score(X[sil_idx], lab[sil_idx]) if k > 1 else np.nan,
                         "min_cluster": int(np.bincount(lab, minlength=k).min())})
sel = pd.DataFrame(rows)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
d0 = sel[(sel.reg_covar == 1e-6)]
axes[0].plot(d0.k, d0.bic / 1e3, "o-", color=C_NEUTRAL, label="full, sin regularizar")
for cov, col in zip(["full", "diag", "tied", "spherical"], CLUSTER_PALETTE):
    d = sel[(sel.reg_covar == 0.05) & (sel["cov"] == cov)]
    axes[0].plot(d.k, d.bic / 1e3, "o-", color=col, label=f"{cov}, reg=0.05")
    axes[1].plot(d.k, d.silhouette, "o-", color=col, label=cov)
axes[0].set_title("BIC (miles) — menor es mejor"); axes[0].set_xlabel("K"); axes[0].legend(fontsize=8)
axes[1].set_title("Silhouette (muestra de 6.000)"); axes[1].set_xlabel("K"); axes[1].legend(fontsize=8)
d = sel[(sel.reg_covar == 0.05) & (sel["cov"] == "full")].copy()
d["mejora_bic_%"] = -d.bic.pct_change() * 100
axes[2].bar(d.k.astype(str), d["mejora_bic_%"], color=CLUSTER_PALETTE[0])
for x, (v, m) in enumerate(zip(d["mejora_bic_%"], d.min_cluster)):
    if not np.isnan(v):
        axes[2].text(x, v + 0.5, f"mín={m}", ha="center", fontsize=8)
axes[2].set_title("Mejora relativa del BIC al sumar una componente (full)"); axes[2].set_xlabel("K"); axes[2].set_ylabel("%")
save_fig(fig, "04_seleccion_k")
plt.show()
d[["k", "bic", "aic", "silhouette", "min_cluster", "mejora_bic_%"]].round(3)

# %% [markdown]
# **Decisión: K = 4, covarianza `full`, `reg_covar = 0,05`.**
# - Para cualquier K, `full` tiene el menor BIC de los cuatro tipos de covarianza: las variables financieras están
#   correlacionadas (deuda ↔ utilización ↔ pago) y la covarianza completa lo captura.
# - El BIC presenta un **codo en K = 3–4**: la mejora relativa cae de 21,5 % (1→2) y 8,1 % (2→3) a menos del 3 % a
#   partir de 3→4. Entre 3 y 4 se elige **4**, porque la cuarta componente es un perfil sustantivo (≈ 1.500 clientes,
#   5 %) con un riesgo muy distinto. Desde K = 5, en cambio, aparecen componentes de apenas ~300 clientes (1 %) que
#   modelan picos de los datos y no perfiles reales: sería sobresegmentación.
# - El silhouette cae de forma monótona al aumentar K, algo esperable en GMM (no optimiza distancias). Por eso se usa
#   como apoyo y no como criterio principal: con K = 4 todavía es positivo (≈ 0,25).
# - Con 4 grupos se obtiene una segmentación accionable para la mesa de crédito.

# %%
K = 4
gmm = GaussianMixture(K, covariance_type="full", reg_covar=0.05, n_init=10, random_state=SEED).fit(X)
print("Convergió:", gmm.converged_, "| iteraciones EM:", gmm.n_iter_, "| log-verosimilitud media:", round(gmm.score(X), 4))
resp = gmm.predict_proba(X)
lab_raw = resp.argmax(1)

# Se ordenan los clusters por riesgo de historial (AVG_PAY_STATUS medio) para nombres estables
order = F.groupby(lab_raw)["AVG_PAY_STATUS"].mean().sort_values().index
remap = {old: new for new, old in enumerate(order)}
lab = np.vectorize(remap.get)(lab_raw)
resp = resp[:, order]
pd.Series(lab).value_counts().sort_index().rename("clientes").to_frame().assign(peso_pi=np.round(gmm.weights_[order], 3))

# %% [markdown]
# ### 2.2 Estabilidad
# Se reentrena con 5 semillas distintas y se compara la asignación con el Índice de Rand Ajustado (ARI = 1: idénticas).

# %%
aris = []
for s in range(1, 6):
    g2 = GaussianMixture(K, covariance_type="full", reg_covar=0.05, n_init=3, random_state=SEED + s).fit(X)
    aris.append(adjusted_rand_score(lab, g2.predict(X)))
print("ARI entre semillas:", np.round(aris, 3), "| media:", round(float(np.mean(aris)), 3))

# %% [markdown]
# ## 3. Perfilamiento de los grupos

# %%
prof = df.assign(cluster=lab).groupby("cluster").agg(
    clientes=("AGE", "size"), limite_mediano=("LIMIT_BAL", "median"), edad_media=("AGE", "mean"),
    deuda_media=("AVG_BILL", "median"), utilizacion=("UTIL_RATIO", "mean"), pago_medio=("AVG_PAY_AMT", "median"),
    ratio_pago=("PAY_RATIO", "mean"), estado_pago_medio=("PAY_1", "mean"), meses_atraso=("N_DELAYS", "mean"))
prof["%_clientes"] = prof.clientes / prof.clientes.sum() * 100
prof.round(2)

# %%
names = {}
for c, r in prof.iterrows():
    if r.utilizacion < 0.1 and r.deuda_media < 1000:
        names[c] = "Inactivos"
    elif r.utilizacion < 0.2:
        names[c] = "Totaleros (pagan todo)"
    elif r.meses_atraso > 2:
        names[c] = "Morosos endeudados"
    else:
        names[c] = "Revolventes (pago mínimo)"
prof.insert(0, "perfil", prof.index.map(names))
prof[["perfil", "clientes", "%_clientes", "limite_mediano", "utilizacion", "ratio_pago", "meses_atraso"]].round(2)

# %%
z = (F.assign(cluster=lab).groupby("cluster").mean() - F.mean()) / F.std()
z.index = [f"{c}: {names[c]}" for c in z.index]
fig, ax = plt.subplots(figsize=(11, 3.6))
sns.heatmap(z, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "desvíos respecto a la media"})
ax.set_title("Perfil de cada componente (medias estandarizadas)")
save_fig(fig, "04_perfiles")
plt.show()

# %% [markdown]
# ## 4. Visualización (proyección PCA solo para graficar)
# Se proyecta a 2D con PCA para visualizar. El modelo se ajustó en las 7 dimensiones; las elipses son la proyección de
# $\boldsymbol{\Sigma}_k$ (2 desvíos estándar).

# %%
pca = PCA(2, random_state=SEED).fit(X)
P = pca.transform(X)
print("Varianza explicada por los 2 componentes de visualización:", pca.explained_variance_ratio_.round(3))
fig, ax = plt.subplots(figsize=(9, 6.5))
show = rng.choice(len(X), 8000, replace=False)
for c in range(K):
    m = show[lab[show] == c]
    ax.scatter(P[m, 0], P[m, 1], s=6, alpha=0.35, color=CLUSTER_PALETTE[c], label=f"{c}: {names[c]}")
    mu = pca.transform(gmm.means_[order[c]][None])[0]
    cov2 = pca.components_ @ gmm.covariances_[order[c]] @ pca.components_.T
    vals, vecs = np.linalg.eigh(cov2)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse(mu, 4 * np.sqrt(vals[1]), 4 * np.sqrt(vals[0]), angle=ang, fill=False,
                         lw=2.2, color=CLUSTER_PALETTE[c]))
    ax.scatter(*mu, marker="X", s=160, color="k")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})"); ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
ax.set_title("Componentes GMM proyectadas en 2D")
ax.legend(markerscale=3, loc="best", fontsize=9)
save_fig(fig, "04_clusters_pca")
plt.show()

# %% [markdown]
# ## 5. Probabilidades de pertenencia (asignación blanda)

# %%
pmax = resp.max(1)
entropy = -(resp * np.log(resp + 1e-12)).sum(1) / np.log(K)    # entropía normalizada a [0, 1]
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(pmax, bins=40, color=CLUSTER_PALETTE[0])
axes[0].axvline(0.7, ls="--", color=C_BAD)
axes[0].set_title("Probabilidad máxima de pertenencia por cliente"); axes[0].set_xlabel("max_k γ_ik")
for c in range(K):
    axes[1].hist(pmax[lab == c], bins=30, alpha=0.55, color=CLUSTER_PALETTE[c], label=names[c], density=True)
axes[1].set_title("Confianza de asignación por componente"); axes[1].legend(fontsize=8)
save_fig(fig, "04_probabilidades")
plt.show()
amb = (pmax < 0.7).mean()
print(f"Clientes con asignación clara (p ≥ 0,9): {(pmax >= 0.9).mean():.1%}")
print(f"Clientes ambiguos (p < 0,7): {amb:.1%}")
print(f"Entropía normalizada media: {entropy.mean():.3f}")
pd.DataFrame(resp, columns=[f"γ_{c}" for c in range(K)]).assign(cluster=lab).groupby("cluster").mean().round(3)

# %%
print("Ejemplos de clientes ambiguos (entre dos perfiles):")
ex = pd.DataFrame(resp.round(3), columns=[names[c] for c in range(K)], index=df.index)
ex.join(df[["LIMIT_BAL", "UTIL_RATIO", "PAY_RATIO", "N_DELAYS"]].round(2))[pmax < 0.6].head(6)

# %% [markdown]
# %%
top2 = np.sort(np.argsort(-resp, 1)[:, :2], 1)
pairs = pd.Series([f"{names[a]} ↔ {names[b]}" for a, b in top2[pmax < 0.7]]).value_counts()
print("Pares de perfiles entre los que dudan los clientes ambiguos (p < 0,7):")
pairs

# %% [markdown]
# **Interpretación.** El 87 % de los clientes pertenece a un perfil con probabilidad ≥ 0,9, y solo un 4,7 % es ambiguo
# (< 0,7). La frontera más frecuente es la que separa "Revolventes" de "Morosos endeudados": son clientes
# "en transición", que empiezan a atrasarse y conviene vigilar. Esta información **no existe en K-Means**, que solo
# entrega una asignación dura.

# %% [markdown]
# ## 6. Validación externa: riesgo de incumplimiento por perfil
# La etiqueta `DEFAULT` **no se usó** para entrenar. Ahora se usa solo para comprobar si los perfiles descubiertos
# tienen relevancia para el riesgo crediticio.

# %%
risk = df.assign(cluster=lab).groupby("cluster")["DEFAULT"].agg(["mean", "size"])
risk.index = [f"{c}: {names[c]}" for c in risk.index]
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.barh(risk.index, risk["mean"], color=[CLUSTER_PALETTE[c] for c in range(K)])
for i, v in enumerate(risk["mean"]):
    ax.text(v + 0.01, i, f"{v:.1%}", va="center")
ax.axvline(df.DEFAULT.mean(), ls="--", color="k", lw=1, label=f"Media global {df.DEFAULT.mean():.1%}")
ax.set_xlabel("Tasa de incumplimiento observada"); ax.set_title("Incumplimiento por perfil GMM (validación externa)")
ax.legend(); ax.set_xlim(0, 0.8)
save_fig(fig, "04_default_por_perfil")
plt.show()
risk.round(3)

# %% [markdown]
# **Conclusiones**
# - GMM encuentra 4 perfiles financieros coherentes, sin usar la etiqueta. El perfil **"Morosos endeudados"** (bajo
#   límite, alta utilización, pagos mínimos y atrasos) tiene una tasa de incumplimiento cercana a 3 veces la media.
# - Los **"Totaleros"** (pagan casi todo lo que deben) son los de menor riesgo.
# - Hallazgo no evidente: los **"Inactivos"** (límite alto pero sin uso) incumplen más que los totaleros. Que no
#   usen la tarjeta no garantiza bajo riesgo; podría reflejar clientes que concentran su deuda en otras entidades.
# - Las probabilidades de pertenencia permiten un monitoreo graduado (p. ej. alertar cuando un cliente revolvente
#   aumenta su probabilidad de pertenecer al perfil moroso).

# %%
out = pd.DataFrame(resp, columns=[f"prob_c{c}" for c in range(K)], index=df.index)
out["cluster"] = lab
out["perfil"] = out.cluster.map(names)
out.to_csv(PROCESSED / "gmm_clusters.csv", index_label="ROW")
dsel = sel[(sel.reg_covar == 0.05) & (sel["cov"] == "full")]
save_results("unsupervised", {
    "K": K, "covariance_type": "full", "reg_covar": 0.05,
    "seleccion_full": dsel[["k", "bic", "aic", "silhouette", "min_cluster"]].round(4).to_dict(orient="records"),
    "bic_por_cov_k4": sel[(sel.reg_covar == 0.05) & (sel.k == 4)].set_index("cov").bic.round(1).to_dict(),
    "silhouette_k4": float(dsel[dsel.k == 4].silhouette.iloc[0]),
    "ari_semillas": [float(a) for a in aris],
    "perfiles": {names[c]: {"cluster": int(c), "clientes": int(prof.loc[c, "clientes"]),
                            "pct": float(prof.loc[c, "%_clientes"]),
                            "limite_mediano": float(prof.loc[c, "limite_mediano"]),
                            "utilizacion": float(prof.loc[c, "utilizacion"]),
                            "ratio_pago": float(prof.loc[c, "ratio_pago"]),
                            "meses_atraso": float(prof.loc[c, "meses_atraso"]),
                            "tasa_default": float(df.DEFAULT[lab == c].mean())} for c in range(K)},
    "pct_asignacion_clara_090": float((pmax >= 0.9).mean()), "pct_ambiguos_070": float(amb),
    "entropia_media": float(entropy.mean()),
    "pca_var_visual": pca.explained_variance_ratio_.round(4).tolist(),
})

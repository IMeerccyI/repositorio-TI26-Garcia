# %% [markdown]
# # 03 · Aprendizaje supervisado — Árbol de decisión
# **Tarea:** clasificar solicitudes según su riesgo crediticio (`DEFAULT` = 1 incumple / 0 cumple) a partir de
# ingresos (proxy `LIMIT_BAL`), endeudamiento, historial y capacidad de pago.
#
# **Fundamento.** Un árbol CART divide recursivamente el espacio de variables con preguntas binarias `x_j ≤ t`. En cada
# nodo elige la división que maximiza la reducción de impureza:
#
# $$\Delta I = I(\text{padre}) - \frac{n_L}{n} I(L) - \frac{n_R}{n} I(R)$$
#
# con dos criterios de impureza para clases con proporciones $p_k$:
# - **Gini:** $G = 1 - \sum_k p_k^2$
# - **Entropía:** $H = -\sum_k p_k \log_2 p_k$ (la reducción de entropía es la *ganancia de información*).
#
# La predicción de una hoja es la proporción de incumplidores en ella (probabilidad estimada de default).
# Se analizan la **profundidad** (control de sobreajuste) y el **criterio de división**.

# %%
import sys
sys.path.append("..")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict, cross_validate
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, roc_curve, precision_recall_curve,
                             classification_report)
from sklearn.inspection import permutation_importance
from src.common import PROCESSED, SEED, C_GOOD, C_BAD, C_NEUTRAL, setup_plots, save_fig, save_results

setup_plots()
X_train = pd.read_csv(PROCESSED / "X_train.csv", index_col="ROW")
X_test = pd.read_csv(PROCESSED / "X_test.csv", index_col="ROW")
y_train = pd.read_csv(PROCESSED / "y_train.csv", index_col="ROW")["DEFAULT"]
y_test = pd.read_csv(PROCESSED / "y_test.csv", index_col="ROW")["DEFAULT"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
print(X_train.shape, X_test.shape)

# %% [markdown]
# ## 1. Línea base: árbol sin restricciones
# Sin límite de profundidad el árbol memoriza el entrenamiento: sirve para evidenciar el sobreajuste.

# %%
full = DecisionTreeClassifier(random_state=SEED).fit(X_train, y_train)
print(f"Profundidad alcanzada: {full.get_depth()} | hojas: {full.get_n_leaves()}")
print(f"Accuracy train: {full.score(X_train, y_train):.3f} | test: {full.score(X_test, y_test):.3f}")
print(f"ROC-AUC test: {roc_auc_score(y_test, full.predict_proba(X_test)[:, 1]):.3f}")

# %% [markdown]
# ## 2. Análisis de la profundidad y del criterio de división
# Validación cruzada estratificada de 5 particiones sobre entrenamiento, para profundidades 1–20 y ambos criterios.

# %%
depths = range(1, 21)
rows = []
for crit in ["gini", "entropy"]:
    for d in depths:
        res = cross_validate(DecisionTreeClassifier(max_depth=d, criterion=crit, random_state=SEED),
                             X_train, y_train, cv=cv, scoring="roc_auc", return_train_score=True)
        rows.append({"criterio": crit, "profundidad": d,
                     "auc_train": res["train_score"].mean(), "auc_cv": res["test_score"].mean(),
                     "auc_cv_std": res["test_score"].std()})
depth_df = pd.DataFrame(rows)

fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, crit in zip(axes, ["gini", "entropy"]):
    d = depth_df[depth_df.criterio == crit]
    ax.plot(d.profundidad, d.auc_train, "o-", color=C_NEUTRAL, label="Entrenamiento")
    ax.plot(d.profundidad, d.auc_cv, "o-", color=C_GOOD, label="Validación cruzada")
    ax.fill_between(d.profundidad, d.auc_cv - d.auc_cv_std, d.auc_cv + d.auc_cv_std, color=C_GOOD, alpha=0.15)
    best = d.loc[d.auc_cv.idxmax()]
    ax.axvline(best.profundidad, ls="--", color=C_BAD, lw=1)
    ax.annotate(f"máx CV = {best.auc_cv:.3f}\nprof. = {int(best.profundidad)}", (best.profundidad, best.auc_cv),
                xytext=(best.profundidad + 2, best.auc_cv - 0.08), arrowprops=dict(arrowstyle="->"))
    ax.set_title(f"Criterio: {crit}")
    ax.set_xlabel("Profundidad máxima")
axes[0].set_ylabel("ROC-AUC")
axes[0].legend()
fig.suptitle("Curva de complejidad: sesgo vs. varianza según la profundidad", fontweight="bold", y=1.02)
save_fig(fig, "03_profundidad")
plt.show()
depth_df.pivot(index="profundidad", columns="criterio", values="auc_cv").round(4).T

# %% [markdown]
# **Interpretación.** Con profundidad 1–2 el árbol es demasiado simple (subajuste). El AUC de validación alcanza su
# máximo entre las profundidades 4 y 6 (≈ 0,77) y desde 7 cae de forma sostenida, mientras el de entrenamiento sigue
# subiendo hacia 1: el modelo empieza a memorizar ruido (sobreajuste). Gini y entropía producen curvas muy parecidas
# hasta profundidad 6; en árboles profundos la entropía se degrada algo más lento. La diferencia entre criterios es
# mucho menor que el efecto de la profundidad.

# %% [markdown]
# ## 3. Búsqueda de hiperparámetros (GridSearchCV)
# Además de la profundidad se ajusta `min_samples_leaf` (tamaño mínimo de hoja, otra forma de regularizar) y
# `class_weight` (`balanced` repondera las clases en proporción inversa a su frecuencia, para atender el desbalance).
# Se optimiza **ROC-AUC**, que no depende del umbral de decisión.

# %%
grid = GridSearchCV(
    DecisionTreeClassifier(random_state=SEED),
    {"max_depth": [3, 4, 5, 6, 7, 8, 10],
     "min_samples_leaf": [1, 20, 50, 100, 200],
     "criterion": ["gini", "entropy"],
     "class_weight": [None, "balanced"]},
    scoring="roc_auc", cv=cv, n_jobs=-1)
grid.fit(X_train, y_train)
print("Mejores hiperparámetros:", grid.best_params_)
print(f"ROC-AUC CV: {grid.best_score_:.4f}")
top = pd.DataFrame(grid.cv_results_).sort_values("rank_test_score")[
    ["param_max_depth", "param_min_samples_leaf", "param_criterion", "param_class_weight", "mean_test_score", "std_test_score"]].head(10)
top.round(4)

# %% [markdown]
# ## 4. Selección del umbral de decisión
# El árbol entrega una probabilidad de incumplimiento. El umbral por defecto (0,5) no es óptimo con clases
# desbalanceadas, así que se elige el umbral que maximiza **F1** usando predicciones *out-of-fold* del entrenamiento
# (nunca el conjunto de prueba).

# %%
best = grid.best_estimator_
oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
prec, rec, thr = precision_recall_curve(y_train, oof)
f1s = 2 * prec * rec / (prec + rec + 1e-12)
best_thr = float(thr[np.argmax(f1s[:-1])])
print(f"Umbral óptimo (F1 out-of-fold): {best_thr:.3f}")

# %% [markdown]
# ## 5. Evaluación en el conjunto de prueba

# %%
proba = best.predict_proba(X_test)[:, 1]

def metrics(y, p, t):
    pred = (p >= t).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}

m05, mopt = metrics(y_test, proba, 0.5), metrics(y_test, proba, best_thr)
mfull = metrics(y_test, full.predict_proba(X_test)[:, 1], 0.5)
comp = pd.DataFrame({"Árbol sin restricción": mfull, "Árbol óptimo (umbral 0,5)": m05,
                     f"Árbol óptimo (umbral {best_thr:.2f})": mopt}).T
comp.round(4)

# %%
print(classification_report(y_test, (proba >= best_thr).astype(int), target_names=["Cumple", "Incumple"], digits=3))

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
for ax, t, title in [(axes[0], 0.5, "Umbral 0,5"), (axes[1], best_thr, f"Umbral {best_thr:.2f}")]:
    cm = confusion_matrix(y_test, (proba >= t).astype(int))
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Cumple", "Incumple"], yticklabels=["Cumple", "Incumple"])
    ax.set_xlabel("Predicción"); ax.set_ylabel("Real"); ax.set_title(f"Matriz de confusión · {title}")
fpr, tpr, _ = roc_curve(y_test, proba)
axes[2].plot(fpr, tpr, color=C_GOOD, lw=2, label=f"Árbol óptimo (AUC = {m05['roc_auc']:.3f})")
fpr2, tpr2, _ = roc_curve(y_test, full.predict_proba(X_test)[:, 1])
axes[2].plot(fpr2, tpr2, color=C_NEUTRAL, lw=1.5, label=f"Sin restricción (AUC = {mfull['roc_auc']:.3f})")
axes[2].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[2].set_xlabel("Tasa de falsos positivos"); axes[2].set_ylabel("Tasa de verdaderos positivos")
axes[2].set_title("Curva ROC (prueba)"); axes[2].legend(loc="lower right")
save_fig(fig, "03_confusion_roc")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(6, 4))
p_, r_, _ = precision_recall_curve(y_test, proba)
ax.plot(r_, p_, color=C_BAD, lw=2, label=f"AP = {m05['pr_auc']:.3f}")
ax.axhline(y_test.mean(), ls="--", color="k", lw=0.8, label=f"Azar = {y_test.mean():.3f}")
ax.scatter(mopt["recall"], mopt["precision"], color="k", zorder=5, label=f"Umbral {best_thr:.2f}")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Curva Precision–Recall (prueba)"); ax.legend()
save_fig(fig, "03_pr")
plt.show()

# %% [markdown]
# ## 6. Interpretación del árbol
# ### 6.1 Estructura (primeros niveles)

# %%
fig, ax = plt.subplots(figsize=(22, 9))
plot_tree(best, max_depth=3, feature_names=X_train.columns, class_names=["Cumple", "Incumple"],
          filled=True, rounded=True, impurity=True, proportion=True, fontsize=9, ax=ax)
ax.set_title("Árbol de decisión óptimo — primeros 3 niveles", fontsize=15, fontweight="bold")
save_fig(fig, "03_arbol")
plt.show()

# %%
small = DecisionTreeClassifier(max_depth=3, criterion=grid.best_params_["criterion"], random_state=SEED).fit(X_train, y_train)
print("Reglas de un árbol de profundidad 3 (versión explicable):\n")
print(export_text(small, feature_names=list(X_train.columns), show_weights=False, decimals=2))

# %% [markdown]
# ### 6.2 Criterio de división: primera partición con Gini y con entropía

# %%
for crit in ["gini", "entropy"]:
    stump = DecisionTreeClassifier(max_depth=1, criterion=crit, random_state=SEED).fit(X_train, y_train)
    f, t = X_train.columns[stump.tree_.feature[0]], stump.tree_.threshold[0]
    imp = stump.tree_.impurity
    print(f"{crit:8s}: divide por {f} <= {t:.2f} | impureza raíz = {imp[0]:.4f} -> hijos = {imp[1]:.4f}, {imp[2]:.4f}")

# %% [markdown]
# ### 6.3 Importancia de variables

# %%
imp = pd.Series(best.feature_importances_, index=X_train.columns).sort_values(ascending=False)
perm = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
perm_s = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
imp.head(12)[::-1].plot.barh(ax=axes[0], color=C_GOOD)
axes[0].set_title("Importancia por reducción de impureza")
perm_s.head(12)[::-1].plot.barh(ax=axes[1], color=C_BAD)
axes[1].set_title("Importancia por permutación (caída de AUC en prueba)")
save_fig(fig, "03_importancia")
plt.show()
imp.head(10).round(4)

# %% [markdown]
# **Lectura de negocio.**
# - La raíz divide por **historial de pagos** con ambos criterios (`PAY_1 ≤ 1,5`): un cliente con 2 o más meses de
#   atraso en el último mes pasa a la rama de alto riesgo. `PAY_1` y `MAX_DELAY` concentran ≈ 79 % de la importancia.
# - Dentro de la rama de alto riesgo, el **ratio de pago** (`PAY_RATIO ≤ 0,15`) separa a quienes casi no pagan su deuda
#   (capacidad de pago). En la rama al día, el árbol usa el pago medio (`AVG_PAY_AMT`), el límite (`LIMIT_BAL`, proxy de
#   ingresos) y la utilización (`UTIL_RATIO`, endeudamiento).
# - En el árbol de profundidad 3, varias hojas hermanas predicen la misma clase con umbral 0,5, pero sus
#   probabilidades de incumplimiento son distintas. Por eso conviene trabajar con la **probabilidad** y un umbral ajustado.
# - Las variables demográficas tienen un papel marginal. Sexo y estado civil no aparecen entre las 10 más
#   importantes, y la educación solo interviene en una división secundaria (`EDUCATION_Posgrado`, nivel 3). Desde la
#   equidad esto es deseable, aunque en producción convendría auditar ese uso.

# %%
pd.DataFrame({"proba_default": proba, "DEFAULT": y_test.values}, index=X_test.index).to_csv(
    PROCESSED / "tree_test_proba.csv", index_label="ROW")
save_results("supervised", {
    "best_params": grid.best_params_, "cv_roc_auc": grid.best_score_, "umbral_f1": best_thr,
    "test_umbral_05": m05, "test_umbral_opt": mopt, "test_arbol_sin_restriccion": mfull,
    "arbol_sin_restriccion": {"profundidad": int(full.get_depth()), "hojas": int(full.get_n_leaves()),
                              "acc_train": float(full.score(X_train, y_train))},
    "profundidad_resultante": int(best.get_depth()), "hojas": int(best.get_n_leaves()),
    "importancia_top10": imp.head(10).round(4).to_dict(),
    "permutacion_top10": perm_s.head(10).round(4).to_dict(),
    "curva_profundidad": depth_df.round(4).to_dict(orient="records"),
    "matriz_confusion_opt": confusion_matrix(y_test, (proba >= best_thr).astype(int)).tolist(),
})

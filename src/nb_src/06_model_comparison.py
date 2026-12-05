# %% [markdown]
# # 06 · Comparación e integración de los tres enfoques
# Los tres modelos responden preguntas distintas sobre el mismo problema de riesgo crediticio:
#
# | Enfoque | Pregunta que responde | Usa la etiqueta | Salida |
# |---|---|---|---|
# | **Árbol de decisión** (supervisado) | ¿Este cliente va a incumplir? | Sí, como objetivo | Probabilidad de default + reglas |
# | **GMM** (no supervisado) | ¿Qué tipos de clientes existen? | No (solo para validar) | Perfil y probabilidad de pertenencia |
# | **DQN** (refuerzo) | ¿Qué decisión maximiza la utilidad del banco? | Solo como consecuencia (recompensa) | Política Aprobar/Rechazar/Revisar |
#
# Por eso no se comparan con una única métrica. Se compara lo que aporta cada uno, cuánto coinciden entre sí y cuál
# es su valor para la decisión de crédito.

# %%
import sys
sys.path.append("..")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from src.common import PROCESSED, ACTION_COLORS, CLUSTER_PALETTE, C_GOOD, C_BAD, C_NEUTRAL, setup_plots, save_fig, load_results, save_results
from src.credit_env import ACTIONS

setup_plots()
sup, uns, rl = load_results("supervised"), load_results("unsupervised"), load_results("reinforcement")
dec = pd.read_csv(PROCESSED / "dqn_test_decisions.csv", index_col="ROW")
print(dec.shape)
dec.head()

# %% [markdown]
# ## 1. Resumen de resultados por enfoque

# %%
t05, topt = sup["test_umbral_05"], sup["test_umbral_opt"]
summary = pd.DataFrame([
    {"Enfoque": "Supervisado", "Algoritmo": "Árbol de decisión",
     "Configuración": f"criterio={sup['best_params']['criterion']}, profundidad={sup['best_params']['max_depth']}, "
                      f"min_samples_leaf={sup['best_params']['min_samples_leaf']}",
     "Resultado principal": f"ROC-AUC={t05['roc_auc']:.3f} · F1={topt['f1']:.3f} · Recall={topt['recall']:.3f} (umbral {sup['umbral_f1']:.2f})"},
    {"Enfoque": "No supervisado", "Algoritmo": "Gaussian Mixture Model",
     "Configuración": f"K={uns['K']}, covarianza={uns['covariance_type']}, reg_covar={uns['reg_covar']}",
     "Resultado principal": f"Silhouette={uns['silhouette_k4']:.3f} · ARI estabilidad={np.mean(uns['ari_semillas']):.3f} · "
                            f"{uns['pct_asignacion_clara_090']:.0%} asignación clara"},
    {"Enfoque": "Refuerzo", "Algoritmo": "Deep Q-Network",
     "Configuración": f"{rl['episodios']} episodios, γ={rl['dqn_config']['gamma']}, lr={rl['dqn_config']['lr']}",
     "Resultado principal": f"Utilidad/jornada={rl['resultados_prueba']['DQN (agente)']['recompensa_media']:.2f} vs "
                            f"árbol+umbral={rl['resultados_prueba']['Árbol + umbral p*']['recompensa_media']:.2f}"},
])
summary

# %% [markdown]
# ## 2. ¿Coinciden los modelos? Riesgo por perfil GMM visto por los tres enfoques

# %%
prof = dec.groupby("perfil").agg(
    clientes=("DEFAULT", "size"),
    default_real=("DEFAULT", "mean"),
    proba_media_arbol=("proba_arbol", "mean"),
    dqn_aprueba=("accion", lambda a: (a == "Aprobar").mean()),
    dqn_rechaza=("accion", lambda a: (a == "Rechazar").mean()),
    dqn_revisa=("accion", lambda a: (a == "Revisar").mean()),
).sort_values("default_real")
prof.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.4))
x = np.arange(len(prof))
w = 0.38
axes[0].bar(x - w / 2, prof.default_real, w, color=C_BAD, label="Incumplimiento real")
axes[0].bar(x + w / 2, prof.proba_media_arbol, w, color=C_GOOD, label="Probabilidad media del árbol")
axes[0].set_xticks(x, [n.replace(" (", "\n(") for n in prof.index])
axes[0].set_title("Perfil GMM vs. riesgo (real y estimado por el árbol)"); axes[0].legend()
bottom = np.zeros(len(prof))
for a, col in zip(["dqn_aprueba", "dqn_rechaza", "dqn_revisa"], ACTIONS):
    axes[1].bar(x, prof[a], bottom=bottom, color=ACTION_COLORS[col], label=col)
    bottom += prof[a].values
axes[1].set_xticks(x, [n.replace(" (", "\n(") for n in prof.index])
axes[1].set_title("Decisión del agente DQN por perfil GMM"); axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
save_fig(fig, "06_integracion")
plt.show()

# %% [markdown]
# Los tres enfoques son **consistentes**. El perfil con mayor incumplimiento real según GMM es también el que el
# árbol puntúa con mayor probabilidad y el que el DQN menos aprueba. Esto valida los modelos de forma cruzada: tres
# métodos con supuestos distintos llegan a la misma lectura del riesgo.

# %% [markdown]
# ## 3. Acuerdo entre la decisión del árbol y la del DQN

# %%
tree_dec = np.where(dec.proba_arbol < rl["p_star"], "Aprobar", "Rechazar")
dqn_bin = np.where(dec.accion == "Aprobar", "Aprobar", np.where(dec.accion == "Rechazar", "Rechazar", "Revisar"))
ct = pd.crosstab(pd.Series(tree_dec, name="Árbol + umbral p*"), pd.Series(dqn_bin, name="DQN"))
print(ct)
mask = dqn_bin != "Revisar"
kappa = cohen_kappa_score(tree_dec[mask], dqn_bin[mask])
print(f"\nκ de Cohen (excluyendo revisiones): {kappa:.3f}")
print(f"AUC de la probabilidad del árbol: {roc_auc_score(dec.DEFAULT, dec.proba_arbol):.3f}")
print(f"AUC del puntaje del DQN (Q_rechazar − Q_aprobar): {roc_auc_score(dec.DEFAULT, dec.Q_rechazar - dec.Q_aprobar):.3f}")

# %% [markdown]
# El árbol y el DQN tienen un **acuerdo moderado** (κ ≈ 0,53): coinciden en la mayoría de los casos claros y difieren en
# la franja intermedia. El puntaje implícito del DQN, la diferencia entre el valor de rechazar y el de aprobar, ordena
# a los clientes por riesgo con un AUC ≈ 0,68: claramente mejor que el azar (0,5), aunque por debajo del árbol (≈ 0,76).
# Es notable porque el agente **nunca fue entrenado para clasificar**. Su objetivo era la utilidad económica, y aprendió
# a distinguir el riesgo como medio para lograrla. Por eso su puntaje no es el mejor clasificador, pero su política sí
# es la más rentable: también pondera la exposición (el límite) de cada cliente y el uso de la revisión.

# %% [markdown]
# ## 4. Comparación de políticas de decisión (impacto económico)

# %%
res = pd.DataFrame(rl["resultados_prueba"]).T
cols = ["recompensa_media", "tasa_quiebra", "tasa_aprobacion_final", "tasa_incumplimiento_aprobados",
        "malos_detectados", "buenos_rechazados", "pct_revisar"]
res = res[cols].sort_values("recompensa_media", ascending=False)
res.round(3)

# %%
fig, ax = plt.subplots(figsize=(8, 5.5))
for name, r in res.iterrows():
    if "Oráculo" in name:
        continue
    col = C_BAD if name == "DQN (agente)" else C_GOOD
    ax.scatter(r.tasa_aprobacion_final, r.tasa_incumplimiento_aprobados, s=40 + 18 * max(r.recompensa_media + 6, 1),
               color=col, alpha=0.75, edgecolor="k")
    ax.annotate(f"{name}\n({r.recompensa_media:.1f})", (r.tasa_aprobacion_final, r.tasa_incumplimiento_aprobados),
                xytext=(8, 4), textcoords="offset points", fontsize=8.5)
ax.axhline(rl["p_star"], ls=":", color=C_BAD, label="Equilibrio p*")
ax.set_xlabel("Tasa de aprobación final"); ax.set_ylabel("Incumplimiento de la cartera aprobada")
ax.set_title("Compromiso volumen–riesgo de cada política\n(tamaño ∝ utilidad media por jornada)")
ax.legend()
save_fig(fig, "06_volumen_riesgo")
plt.show()

# %% [markdown]
# ## 5. Fortalezas y limitaciones
#
# | Enfoque | Fortalezas | Limitaciones |
# |---|---|---|
# | Árbol de decisión | Reglas legibles y auditables (requisito regulatorio en banca); probabilidad calibrable; rápido | AUC ≈ 0,76; inestable ante pequeños cambios en los datos; fronteras en escalón |
# | GMM | Segmentos con significado de negocio sin etiquetas; pertenencia probabilística (clientes en transición) | Supuesto gaussiano (requiere log y regularización); K se elige con BIC + criterio experto |
# | DQN | Optimiza directamente la utilidad, incorpora costos, capacidad de revisión y capital | Depende de que el simulador sea fiel (márgenes, LGD, analista supuestos); caja negra; costoso de entrenar |
#
# **Integración recomendada para un banco:** el **árbol** como modelo de *scoring* explicable; **GMM** para segmentar
# la cartera y monitorear la migración entre perfiles; y el **DQN** como capa de decisión que combina el riesgo con
# la economía del negocio (costos de revisión, capital disponible), validado siempre contra políticas simples.

# %%
save_results("comparison", {
    "kappa_arbol_dqn": float(kappa),
    "auc_arbol": float(roc_auc_score(dec.DEFAULT, dec.proba_arbol)),
    "auc_puntaje_dqn": float(roc_auc_score(dec.DEFAULT, dec.Q_rechazar - dec.Q_aprobar)),
    "perfil_vs_modelos": prof.round(4).to_dict(orient="index"),
    "acuerdo_arbol_dqn": ct.to_dict(),
})

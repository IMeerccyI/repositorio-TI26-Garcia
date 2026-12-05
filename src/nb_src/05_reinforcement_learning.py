# %% [markdown]
# # 05 · Aprendizaje por refuerzo — Deep Q-Network (DQN)
# **Tarea:** simular un agente que, ante cada solicitud de crédito, decida **Aprobar, Rechazar o enviar a Revisión
# manual**, considerando la rentabilidad y el riesgo de incumplimiento.
#
# ## 1. Fundamento
# El problema se modela como un **Proceso de Decisión de Markov** $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$. El agente
# busca la política $\pi$ que maximiza el retorno descontado $G_t = \sum_{k\ge 0} \gamma^k r_{t+k+1}$. La función
# acción-valor óptima cumple la **ecuación de Bellman**:
#
# $$Q^*(s,a) = \mathbb{E}\left[r + \gamma \max_{a'} Q^*(s', a') \mid s, a\right]$$
#
# Q-Learning tabular no sirve aquí porque el estado es continuo (38 dimensiones). **DQN** (Mnih et al., 2015) aproxima
# $Q(s,a;\theta)$ con una red neuronal y minimiza
#
# $$\mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s')\sim \mathcal{D}}\Big[\big(\underbrace{r + \gamma \max_{a'} Q(s',a';\theta^-)}_{\text{objetivo}} - Q(s,a;\theta)\big)^2\Big]$$
#
# (en la práctica, con pérdida de Huber). DQN se estabiliza con dos mecanismos:
# - **Memoria de repetición** $\mathcal{D}$: se entrena con minilotes aleatorios de transiciones pasadas, lo que rompe la correlación temporal.
# - **Red objetivo** $\theta^-$: una copia congelada de la red, que se actualiza cada $C$ pasos para que el objetivo no se mueva en cada iteración.
#
# La exploración es **ε-greedy**: con probabilidad ε se elige una acción al azar y, si no, $\arg\max_a Q(s,a)$. ε decae linealmente de 1,0 a 0,05.

# %%
import sys
sys.path.append("..")
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from src.common import (PROCESSED, SEED, ACTION_COLORS, C_GOOD, C_BAD, C_NEUTRAL, CLUSTER_PALETTE,
                        setup_plots, save_fig, save_results, set_seed)
from src.credit_env import (CreditEnv, EnvConfig, DQNAgent, DQNConfig, train_dqn, evaluate_policy,
                            ACTIONS, APPROVE, REJECT, REVIEW)

setup_plots()
set_seed(SEED)
torch.set_num_threads(1)     # red pequeña: un hilo es más rápido y reproducible

Xs_tr = pd.read_csv(PROCESSED / "X_train_scaled.csv", index_col="ROW")
Xs_te = pd.read_csv(PROCESSED / "X_test_scaled.csv", index_col="ROW")
lim_tr = pd.read_csv(PROCESSED / "X_train.csv", index_col="ROW")["LIMIT_BAL"]
lim_te = pd.read_csv(PROCESSED / "X_test.csv", index_col="ROW")["LIMIT_BAL"]
y_tr = pd.read_csv(PROCESSED / "y_train.csv", index_col="ROW")["DEFAULT"]
y_te = pd.read_csv(PROCESSED / "y_test.csv", index_col="ROW")["DEFAULT"]
tree_p = pd.read_csv(PROCESSED / "tree_test_proba.csv", index_col="ROW")["proba_default"].reindex(Xs_te.index).values

# %% [markdown]
# ## 2. Diseño del entorno `CreditEnv` (ver `src/credit_env.py`)
# El entorno simula la **mesa de crédito de un banco durante una jornada**. A diferencia de aplicar RL "sobre un CSV",
# aquí hay una dinámica de interacción: el capital del banco cambia con cada decisión, la capacidad de revisión se
# consume, y si el capital se agota el banco quiebra y el episodio termina.
#
# | Elemento | Definición |
# |---|---|
# | **Episodio** | 200 solicitudes muestreadas al azar (sin reemplazo) de clientes reales |
# | **Estado** $s_t$ (38 dim.) | 35 variables estandarizadas del solicitante + capital/capital inicial + avance del episodio + capacidad de revisión restante |
# | **Acciones** | 0 = Aprobar · 1 = Rechazar · 2 = Revisión manual |
# | **Exposición** $E$ | Límite de crédito solicitado / 100.000 NT$ |
# | **Recompensa: Aprobar** | $+m \cdot E$ si paga ($m$ = 12 % margen neto) · $-\text{LGD} \cdot E$ si incumple (LGD = 60 %) |
# | **Recompensa: Rechazar** | $-0{,}02 \cdot E$ si era buen cliente (costo de oportunidad) · 0 si era incumplidor |
# | **Recompensa: Revisar** | costo fijo $-0{,}05$ (5.000 NT$) y un analista con 90 % de acierto decide aprobar o rechazar; máximo 50 revisiones por episodio (25 %). Sin capacidad, la solicitud se pierde (rechazo + costo) |
# | **Terminación** | 200 solicitudes procesadas **o** capital ≤ 0 (quiebra, penalización adicional de −5) |
# | **Capital inicial** | 10 unidades (1.000.000 NT$) |
#
# **Coherencia económica.** El umbral de equilibrio para aprobar es $p^* = m/(m+\text{LGD}) = 0{,}12/0{,}72 \approx 16{,}7\%$.
# Como la tasa media de incumplimiento es 22 %, aprobar a todos pierde dinero; rechazar a todos también (costo de
# oportunidad). La revisión solo conviene en casos dudosos y tiene capacidad limitada. Por eso el agente tiene que
# aprender a **discriminar** el riesgo.
#
# **Separación de datos.** El agente se entrena con solicitantes del conjunto de **entrenamiento** y se evalúa con
# el de **prueba**, que nunca vio.

# %%
cfg = EnvConfig()
env_train = CreditEnv(Xs_tr.values, lim_tr.values, y_tr.values, cfg, seed=SEED)
env_test = CreditEnv(Xs_te.values, lim_te.values, y_te.values, cfg, seed=SEED + 1)
print("Dimensión del estado:", env_train.state_dim, "| acciones:", ACTIONS)
print(f"Umbral de equilibrio p* = {cfg.margin / (cfg.margin + cfg.lgd):.3f}")

s = env_train.reset()
for a in [APPROVE, REJECT, REVIEW]:
    s2, r, done, info = env_train.step(a)
    print(f"acción={ACTIONS[a]:9s} -> recompensa={r:+.3f} | cliente incumple={info['y']} | exposición={info['exposure']:.2f}")

# %% [markdown]
# ## 3. Políticas de referencia
# Para saber si el agente aprende algo útil se lo compara con políticas fijas, evaluadas en el **mismo entorno de prueba**:
# - **Aprobar / Rechazar todo** y **Azar**: cotas inferiores.
# - **Árbol + umbral p\***: usa la probabilidad del árbol de decisión (notebook 03) y aprueba si $\hat p < p^*$.
# - **Árbol + revisión**: aprueba si $\hat p < 0{,}10$, revisa si $0{,}10 \le \hat p < 0{,}45$ (mientras haya capacidad) y rechaza el resto.
# - **Oráculo**: conoce el futuro (cota superior teórica, inalcanzable).

# %%
P_STAR = cfg.margin / (cfg.margin + cfg.lgd)
rng_pol = np.random.default_rng(SEED)

def tree_review(env, s):
    p = tree_p[env.current_idx]
    if p < 0.10:
        return APPROVE
    if p < 0.45 and env.reviews_left > 0:
        return REVIEW
    return REJECT

baselines = {
    "Aprobar todo": lambda env, s: APPROVE,
    "Rechazar todo": lambda env, s: REJECT,
    "Azar": lambda env, s: int(rng_pol.integers(3)),
    "Árbol + umbral p*": lambda env, s: APPROVE if tree_p[env.current_idx] < P_STAR else REJECT,
    "Árbol + revisión": tree_review,
    "Oráculo (cota superior)": lambda env, s: APPROVE if env.y[env.current_idx] == 0 else REJECT,
}
N_EVAL = 200
base_res = {}
for name, pol in baselines.items():
    env_test.rng = np.random.default_rng(999)          # mismas 200 jornadas para todas las políticas
    base_res[name] = evaluate_policy(env_test, pol, N_EVAL)
pd.DataFrame({k: {m: v for m, v in r.items() if m != "rewards"} for k, r in base_res.items()}).T.round(3)

# %% [markdown]
# ## 4. Entrenamiento del DQN
# | Hiperparámetro | Valor | Justificación |
# |---|---|---|
# | Red Q | 38 → 128 → 128 → 3 (ReLU) | Suficiente para relaciones no lineales; pocos parámetros (≈ 22 mil) |
# | γ (descuento) | 0,95 | Las solicitudes son independientes, pero el capital acumulado (riesgo de quiebra) une las decisiones |
# | Tasa de aprendizaje | 5·10⁻⁴ (Adam) | Estable con recompensas de magnitud variable |
# | Memoria de repetición | 50.000 transiciones, minilote 128 | Decorrelaciona las muestras |
# | Red objetivo | copia cada 1.000 pasos | Estabiliza el objetivo de Bellman |
# | ε-greedy | 1,0 → 0,05 en 60.000 pasos | Exploración amplia al inicio |
# | Episodios | 500 (100.000 decisiones) | Hasta que la curva de recompensa se estabiliza |
#
# Cada 25 episodios se evalúa la política **greedy** (ε = 0) en 30 jornadas del conjunto de prueba, para seguir
# la evolución real del agente sin el ruido de la exploración.

# %%
dqn_cfg = DQNConfig(gamma=0.95, lr=5e-4, batch_size=128, buffer_size=50_000, warmup=2_000,
                    target_update=1_000, eps_start=1.0, eps_end=0.05, eps_decay_steps=60_000,
                    hidden=128, train_every=2)
agent = DQNAgent(env_train.state_dim, env_train.n_actions, dqn_cfg, seed=SEED)
EPISODES, CHUNK = 500, 25
hist, evals = {}, []
t0 = time.time()
for start in range(0, EPISODES, CHUNK):
    h = train_dqn(env_train, agent, CHUNK, log_every=0)
    for k, v in h.items():
        hist.setdefault(k, []).extend(v)
    env_test.rng = np.random.default_rng(start)
    ev = evaluate_policy(env_test, lambda env, s: agent.act(s, greedy=True), 30)
    evals.append({"episodio": start + CHUNK, "recompensa": ev["recompensa_media"], "aprobar": ev["pct_aprobar"],
                  "rechazar": ev["pct_rechazar"], "revisar": ev["pct_revisar"],
                  "default_aprobados": ev["tasa_incumplimiento_aprobados"]})
    print(f"episodio {start + CHUNK:4d} | ε={agent.epsilon():.3f} | recompensa entrenamiento (últ. {CHUNK}) = "
          f"{np.mean(h['reward']):6.2f} | evaluación greedy en prueba = {ev['recompensa_media']:6.2f}")
print(f"Tiempo de entrenamiento: {time.time() - t0:.0f} s | pasos totales: {agent.steps:,}")
hist = pd.DataFrame(hist)
evals = pd.DataFrame(evals)

# %% [markdown]
# ## 5. Evolución del agente durante el entrenamiento

# %%
fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
ax = axes[0, 0]
ax.plot(hist.index + 1, hist.reward, color=C_NEUTRAL, alpha=0.3, lw=0.8, label="Recompensa por episodio")
ax.plot(hist.index + 1, hist.reward.rolling(25, min_periods=1).mean(), color=C_GOOD, lw=2, label="Media móvil (25)")
ax.plot(evals.episodio, evals.recompensa, "o-", color=C_BAD, lw=2, label="Evaluación greedy (prueba)")
ax.axhline(base_res["Árbol + umbral p*"]["recompensa_media"], ls="--", color="k", lw=1, label="Árbol + umbral p*")
ax.axhline(0, color="k", lw=0.5)
ax.set_title("Recompensa acumulada por episodio"); ax.set_xlabel("Episodio"); ax.legend(fontsize=8)

ax = axes[0, 1]
roll = hist[["approve", "reject", "review"]].rolling(25, min_periods=1).mean()
ax.stackplot(hist.index + 1, roll.approve, roll.reject, roll.review, labels=ACTIONS,
             colors=[ACTION_COLORS[a] for a in ACTIONS], alpha=0.85)
ax2 = ax.twinx()
ax2.plot(hist.index + 1, hist.epsilon, color="k", ls="--", lw=1.2, label="ε")
ax2.set_ylabel("ε"); ax2.set_ylim(0, 1.05); ax2.grid(False)
ax.set_title("Distribución de acciones (media móvil) y exploración ε"); ax.set_xlabel("Episodio")
ax.set_ylim(0, 1); ax.legend(loc="lower left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)

ax = axes[1, 0]
ax.plot(hist.index + 1, hist.loss, color=C_NEUTRAL, alpha=0.5)
ax.plot(hist.index + 1, hist.loss.rolling(25, min_periods=1).mean(), color=C_GOOD, lw=2)
ax.set_title("Pérdida de Huber media por episodio"); ax.set_xlabel("Episodio"); ax.set_yscale("log")

ax = axes[1, 1]
ax.plot(hist.index + 1, hist.approved_default_rate.rolling(25, min_periods=1).mean(), color=C_BAD, lw=2,
        label="Incumplimiento de aprobados (entrenamiento)")
ax.plot(evals.episodio, evals.default_aprobados, "o-", color="k", label="Incumplimiento de aprobados (prueba, greedy)")
ax.axhline(y_tr.mean(), ls="--", color=C_NEUTRAL, label=f"Tasa base {y_tr.mean():.1%}")
ax.axhline(P_STAR, ls=":", color=C_BAD, label=f"Equilibrio p* = {P_STAR:.1%}")
ax.set_title("Calidad de la cartera aprobada"); ax.set_xlabel("Episodio"); ax.legend(fontsize=8)
fig.suptitle("Evolución del agente DQN", fontweight="bold", fontsize=15, y=1.01)
fig.tight_layout()
save_fig(fig, "05_entrenamiento")
plt.show()

# %% [markdown]
# **Lectura de las curvas.**
# - **Recompensa de entrenamiento:** sube de ≈ 1 (primeros 25 episodios, ε ≈ 1, acciones casi al azar, con jornadas
#   de pérdidas de hasta −17) a ≈ 17 al final. Parte de esa subida se debe a que el agente explora menos (ε baja a 0,05)
#   y deja de tomar decisiones aleatorias costosas.
# - **Evaluación greedy en prueba:** la política greedy supera la línea del árbol + umbral desde muy temprano
#   (≈ 11 en el episodio 25). La red aprende rápido la señal más fuerte, el historial de atrasos. Después mejora de
#   forma más lenta y ruidosa: promedio ≈ 10,8 en las seis primeras evaluaciones y ≈ 11,7 en las seis últimas.
# - **Brecha entrenamiento–prueba:** al final el agente gana ≈ 17 por jornada con clientes de entrenamiento y ≈ 12 con
#   clientes nuevos. Ve repetidamente a los mismos 24.000 clientes y memoriza parte de sus particularidades: es el
#   equivalente del sobreajuste en RL, y por eso se evalúa en clientes nunca vistos.
# - **Acciones:** con ε alto se reparten en tercios. A medida que ε decae, sube la proporción de aprobaciones
#   (≈ 35 % → ≈ 42 %) y se ajusta el uso de la revisión a ≈ 25 %, justo el límite de capacidad del entorno.
# - **Calidad de la cartera:** el incumplimiento de los clientes aprobados baja de ≈ 15 % a ≈ 7–8 % en entrenamiento y
#   a ≈ 9–10 % en prueba, muy por debajo de la tasa base (22 %) y del punto de equilibrio p* (16,7 %). El agente aprendió
#   a seleccionar clientes solo a partir de las recompensas, sin que la etiqueta fuera su objetivo.
# - **Pérdida:** no tiende a cero, porque en RL el objetivo de Bellman cambia a medida que cambia la política, pero se
#   mantiene acotada (≈ 0,03–0,05), sin señales de divergencia.

# %% [markdown]
# ## 6. Evaluación final en el conjunto de prueba (200 jornadas)

# %%
env_test.rng = np.random.default_rng(999)
dqn_res = evaluate_policy(env_test, lambda env, s: agent.act(s, greedy=True), N_EVAL)
all_res = {**{k: v for k, v in base_res.items()}, "DQN (agente)": dqn_res}
table = pd.DataFrame({k: {m: v for m, v in r.items() if m != "rewards"} for k, r in all_res.items()}).T
table = table.sort_values("recompensa_media")
table.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
order_ = table.index.tolist()
cols = [C_BAD if n == "DQN (agente)" else (C_NEUTRAL if "Oráculo" in n else C_GOOD) for n in order_]
axes[0].barh(order_, table.recompensa_media, xerr=table.recompensa_std, color=cols, alpha=0.9, capsize=3)
axes[0].axvline(0, color="k", lw=0.8)
axes[0].set_title("Recompensa media por jornada (± 1 desv.)"); axes[0].set_xlabel("Utilidad (unidades de 100.000 NT$)")
axes[1].boxplot([all_res[n]["rewards"] for n in order_], vert=False, tick_labels=order_, showfliers=False)
axes[1].set_title("Distribución de la recompensa por jornada"); axes[1].set_yticklabels([])
save_fig(fig, "05_comparacion_politicas")
plt.show()

# %% [markdown]
# **Resultados.**
# - **Aprobar todo** pierde dinero y lleva a la quiebra en una de cada cuatro jornadas. **Rechazar todo** también
#   pierde, por el costo de oportunidad. El entorno castiga los extremos, como se esperaba.
# - El **DQN obtiene la mayor utilidad** de todas las políticas realizables. Supera al árbol + umbral p* y al árbol +
#   revisión, que usan un modelo supervisado entrenado explícitamente para predecir el incumplimiento.
# - La ventaja del DQN no viene de aprobar menos, sino de **aprobar más con un riesgo parecido**: frente al árbol +
#   umbral, aprueba más solicitudes (≈ 62 % frente a ≈ 53 %) con una tasa de incumplimiento similar en la cartera
#   aprobada (≈ 10 %), y rechaza a muchos menos buenos clientes (≈ 28 % frente a ≈ 39 %). Además usa la revisión manual
#   para convertir solicitudes dudosas en aprobaciones seguras.
# - La desviación estándar entre jornadas es alta en todas las políticas (±4–6), porque un solo incumplimiento de un
#   cliente con límite alto puede costar varias unidades. La diferencia entre el DQN y los árboles es real pero
#   moderada (≈ 1–2 unidades por jornada), y queda muy lejos del oráculo (≈ 33), que conoce el futuro.
# %% [markdown]
# ## 7. ¿Qué aprendió el agente? Análisis de la política
# Se consulta la política greedy para cada cliente de prueba en un **contexto neutro** (capital inicial, mitad de la
# jornada, 50 % de capacidad de revisión) y se cruza con la probabilidad de incumplimiento del árbol y con los perfiles GMM.

# %%
ctx = np.tile(np.array([1.0, 0.5, 0.5], dtype=np.float32), (len(Xs_te), 1))
S = np.hstack([Xs_te.values.astype(np.float32), ctx])
Q = agent.q_values(S)
act = Q.argmax(1)
dec = pd.DataFrame({"accion": [ACTIONS[a] for a in act], "proba_arbol": tree_p, "DEFAULT": y_te.values,
                    "Q_aprobar": Q[:, 0], "Q_rechazar": Q[:, 1], "Q_revisar": Q[:, 2]}, index=Xs_te.index)
gmm = pd.read_csv(PROCESSED / "gmm_clusters.csv", index_col="ROW")
dec = dec.join(gmm[["perfil"]])
dec.to_csv(PROCESSED / "dqn_test_decisions.csv", index_label="ROW")

bins = [0, 0.1, 0.17, 0.3, 0.45, 0.6, 1.0]
bin_labels = ["< 10 %", "10–17 %", "17–30 %", "30–45 %", "45–60 %", "> 60 %"]
dec["riesgo_arbol"] = pd.cut(dec.proba_arbol, bins, labels=bin_labels, include_lowest=True)
ct = pd.crosstab(dec.riesgo_arbol, dec.accion, normalize="index").reindex(columns=ACTIONS, fill_value=0)
ct2 = pd.crosstab(dec.perfil, dec.accion, normalize="index").reindex(columns=ACTIONS, fill_value=0)
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"wspace": 0.45})
ct.plot.bar(stacked=True, ax=axes[0], color=[ACTION_COLORS[a] for a in ACTIONS], width=0.8, legend=False)
axes[0].set_title("Acción del DQN según la probabilidad de default del árbol")
axes[0].set_xlabel("Probabilidad de default estimada por el árbol (notebook 03)"); axes[0].set_ylabel("Proporción")
axes[0].tick_params(axis="x", rotation=0)
ct2.plot.barh(stacked=True, ax=axes[1], color=[ACTION_COLORS[a] for a in ACTIONS], width=0.8, legend=False)
axes[1].set_title("Acción del DQN por perfil GMM (notebook 04)"); axes[1].set_xlabel("Proporción"); axes[1].set_ylabel("")
handles, labels_ = axes[0].get_legend_handles_labels()
fig.legend(handles, labels_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08), frameon=False)
save_fig(fig, "05_politica")
plt.show()
print("Tasa real de incumplimiento según la acción del DQN:")
dec.groupby("accion")["DEFAULT"].agg(["mean", "size"]).round(3)

# %% [markdown]
# **Interpretación.** Sin conocer el árbol ni los perfiles GMM, el agente llega a una política coherente con ambos:
# - A medida que sube la probabilidad de default estimada por el árbol, la **aprobación cae de forma monótona**
#   (≈ 61 % → ≈ 8 %) y el **rechazo sube** (≈ 5 % → ≈ 67 %). El agente aprendió el mismo orden de riesgo que el modelo supervisado.
# - La **revisión** se usa en todas las franjas (≈ 19–39 % de los casos), con más peso en las franjas por debajo de
#   45 % de probabilidad. En riesgo bajo, revisar a un cliente con límite alto antes de aprobarlo protege contra la
#   pérdida más costosa. En riesgo muy alto, en cambio, el agente prefiere rechazar directamente y no gastar capacidad de revisión.
# - Por perfiles: los **"Morosos endeudados"** se rechazan en ≈ 69 % de los casos y solo se aprueban en ≈ 8 %, mientras
#   que los **"Totaleros"** casi nunca se rechazan (≈ 13 %). Totaleros e Inactivos son los perfiles que más se envían a
#   revisión (≈ 41–42 %): suelen tener límites altos, donde un error de aprobación cuesta más.
# - La tasa real de incumplimiento confirma la lógica: ≈ 14 % entre los aprobados (por debajo de p* = 16,7 %), ≈ 20 %
#   entre los revisados y ≈ 37 % entre los rechazados.

# %% [markdown]
# ## 8. Sensibilidad al contexto: ¿cambia la política cuando el banco tiene poco capital?

# %%
rows = []
for cap in [0.2, 0.5, 1.0, 1.5, 2.0]:
    S2 = np.hstack([Xs_te.values.astype(np.float32), np.tile(np.array([cap, 0.5, 0.5], dtype=np.float32), (len(Xs_te), 1))])
    a2 = agent.q_values(S2).argmax(1)
    rows.append({"capital_relativo": cap, **{ACTIONS[i]: float((a2 == i).mean()) for i in range(3)}})
sens = pd.DataFrame(rows).set_index("capital_relativo")
sens.round(3)

# %% [markdown]
# **Resultado.** La política cambia poco con el capital disponible (unos 7 puntos porcentuales de rechazo entre los
# extremos), y no en la dirección "prudente" que se esperaría: con poco capital rechaza algo menos. La explicación es
# que, con una política razonable, la quiebra casi nunca ocurre durante el entrenamiento (0 % en prueba). El agente
# nunca experimentó las consecuencias de arriesgar con poco capital, así que no tuvo incentivo para aprenderlo. Es una
# **limitación del diseño de recompensas**: para obtener un comportamiento sensible al capital habría que entrenar con
# capital inicial variable o más bajo, o penalizar la cercanía a la quiebra.
# %%
save_results("reinforcement", {
    "env_config": cfg.__dict__, "dqn_config": dqn_cfg.__dict__, "episodios": EPISODES, "pasos": int(agent.steps),
    "p_star": P_STAR,
    "resultados_prueba": {k: {m: (float(v) if m != "rewards" else None) for m, v in r.items() if m != "rewards"}
                          for k, r in all_res.items()},
    "evaluaciones_greedy": evals.round(4).to_dict(orient="records"),
    "recompensa_entrenamiento_inicial_25": float(hist.reward[:25].mean()),
    "recompensa_entrenamiento_final_25": float(hist.reward[-25:].mean()),
    "accion_por_riesgo": {str(k): v for k, v in ct.round(4).to_dict(orient="index").items()},
    "accion_por_perfil": ct2.round(4).to_dict(orient="index"),
    "default_por_accion": dec.groupby("accion")["DEFAULT"].mean().round(4).to_dict(),
    "sensibilidad_capital": sens.round(4).to_dict(orient="index"),
})
pd.DataFrame({"recompensa": hist.reward, "epsilon": hist.epsilon, "loss": hist.loss}).to_csv(
    "../docs/results/dqn_training_history.csv", index_label="episodio")

# Evaluación de riesgo crediticio con Machine Learning

**Universidad del Valle · LI22 — Proyecto ML + Exposición · Grupo 5**
**Integrante:** García Copa Nelson Daniel

Aplicación de tres enfoques de Machine Learning a la evaluación del riesgo crediticio de clientes de tarjetas de crédito:

| Enfoque | Algoritmo | Actividad |
|---|---|---|
| Supervisado | **Árbol de decisión** | Clasificar solicitudes según riesgo de incumplimiento; análisis de profundidad y criterio de división |
| No supervisado | **Gaussian Mixture Models** | Identificar perfiles financieros; número de componentes y probabilidades de pertenencia |
| Refuerzo | **Deep Q-Network** | Agente que aprueba, rechaza o envía a revisión solicitudes considerando rentabilidad y riesgo |

## Dataset

**Default of Credit Card Clients** — UCI Machine Learning Repository
Yeh, I.-C. (2009). https://doi.org/10.24432/C55S3H · Licencia CC BY 4.0

- 30.000 clientes de un banco de Taiwán (abril–septiembre 2005), 25 columnas.
- 3 categóricas nominales (`SEX`, `EDUCATION`, `MARRIAGE`), 6 ordinales de historial de pago (`PAY_1..6`) y 14 numéricas continuas (`LIMIT_BAL`, `AGE`, `BILL_AMT1..6`, `PAY_AMT1..6`).
- Objetivo: `DEFAULT` (1 = incumple el pago del mes siguiente), 22,1 % de positivos.
- Preprocesamiento necesario: 35 duplicados, 399 valores faltantes codificados como categorías no documentadas, variables muy asimétricas, escalas distintas, codificación one-hot.

## Estructura

```
repositorio-TI26-Garcia/
├── README.md
├── data/
│   ├── raw/                      # dataset original de UCI (.xls)
│   └── processed/                # conjuntos limpios, codificados y escalados + salidas de modelos
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_supervised_model.ipynb
│   ├── 04_unsupervised_model.ipynb
│   ├── 05_reinforcement_learning.ipynb
│   └── 06_model_comparison.ipynb
├── docs/
│   ├── informe_final.pdf
│   ├── presentacion.pdf
│   ├── figures/                  # todas las figuras generadas por los notebooks
│   └── results/                  # métricas en JSON usadas por el informe
├── src/
│   ├── common.py                 # rutas, semilla, estilo de gráficos
│   ├── credit_env.py             # entorno de RL (CreditEnv) y agente DQN
│   ├── build_notebooks.py        # genera los .ipynb a partir de src/nb_src
│   └── nb_src/                   # fuente de cada notebook (formato percent)
└── requirements.txt
```

## Cómo reproducir

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.12
pip install -r requirements.txt
# (opcional, solo CPU y más liviano) pip install torch --index-url https://download.pytorch.org/whl/cpu

cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_EDA.ipynb 02_preprocessing.ipynb \
  03_supervised_model.ipynb 04_unsupervised_model.ipynb 05_reinforcement_learning.ipynb 06_model_comparison.ipynb
```

Los notebooks deben ejecutarse en orden: cada uno lee lo que produce el anterior en `data/processed/`. Todas las
semillas están fijadas (`SEED = 42`). El entrenamiento del DQN tarda unos minutos en CPU.

## Resultados principales

**Árbol de decisión** (`entropy`, profundidad 6, `min_samples_leaf=200`)

| Métrica (prueba) | Umbral 0,5 | Umbral ajustado (0,29) |
|---|---|---|
| ROC-AUC | 0,758 | 0,758 |
| Precision | 0,630 | 0,515 |
| Recall | 0,379 | 0,529 |
| F1 | 0,473 | 0,522 |

El árbol sin restricciones (profundidad 40) sobreajusta: ROC-AUC 0,618.

**GMM** (K = 4, covarianza `full`, `reg_covar = 0,05`): cuatro perfiles financieros descubiertos sin usar la etiqueta.

| Perfil | % clientes | Incumplimiento real |
|---|---|---|
| Totaleros (pagan todo) | 32,7 % | 15,4 % |
| Revolventes (pago mínimo) | 51,6 % | 17,4 % |
| Inactivos | 5,1 % | 31,9 % |
| Morosos endeudados | 10,6 % | 61,2 % |

**DQN** — utilidad media por jornada en 200 jornadas de prueba (clientes nunca vistos):

| Política | Utilidad | Default de aprobados |
|---|---|---|
| Oráculo (cota superior) | 33,21 | 0,0 % |
| DQN (agente) | 11,14 | 10,2 % |
| Árbol + revisión | 10,05 | 5,7 % |
| Árbol + umbral p* | 9,31 | 10,7 % |
| Azar | 0,30 | 15,3 % |
| Aprobar todo | -4,15 | 22,5 % |
| Rechazar todo | -5,53 | — |

El análisis completo está en `docs/informe_final.pdf` y la presentación en `docs/presentacion.pdf`.


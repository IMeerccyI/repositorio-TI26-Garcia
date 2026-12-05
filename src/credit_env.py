"""Entorno simulado de originación de créditos y agente Deep Q-Network (DQN).

El entorno reproduce la mesa de crédito de un banco: en cada paso llega una solicitud
(un cliente real del dataset) y el agente decide Aprobar, Rechazar o enviar a Revisión
manual. El resultado (pago / incumplimiento) proviene de la etiqueta real del cliente,
por lo que la dinámica es realista; la revisión manual es un analista imperfecto con
capacidad limitada por episodio. El capital del banco evoluciona con las recompensas y
el episodio termina al procesar todas las solicitudes o si el capital se agota (quiebra).
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

ACTIONS = ["Aprobar", "Rechazar", "Revisar"]
APPROVE, REJECT, REVIEW = 0, 1, 2


@dataclass
class EnvConfig:
    episode_len: int = 200          # solicitudes por episodio (una "jornada" de la mesa de crédito)
    initial_capital: float = 10.0   # capital inicial en unidades de 100.000 NT$
    margin: float = 0.12            # ganancia neta (intereses - costo de fondeo) sobre la exposición
    lgd: float = 0.60               # pérdida dado incumplimiento (Loss Given Default)
    reject_good_cost: float = 0.02  # costo de oportunidad por rechazar a un buen cliente
    review_cost: float = 0.05       # costo fijo de una revisión manual (5.000 NT$)
    review_accuracy: float = 0.90   # probabilidad de que el analista acierte
    review_capacity: float = 0.25   # fracción máxima de solicitudes revisables por episodio
    bankrupt_penalty: float = 5.0   # penalización adicional por agotar el capital
    exposure_unit: float = 100_000  # NT$ por unidad monetaria


class CreditEnv:
    """Entorno episódico con la interfaz reset() / step(a) al estilo Gym."""

    def __init__(self, X, limit_bal, y, config: EnvConfig | None = None, seed: int = 0):
        self.X = np.asarray(X, dtype=np.float32)
        self.exposure = np.asarray(limit_bal, dtype=np.float64) / (config or EnvConfig()).exposure_unit
        self.y = np.asarray(y, dtype=np.int64)
        self.cfg = config or EnvConfig()
        self.rng = np.random.default_rng(seed)
        self.n_actions = 3
        self.state_dim = self.X.shape[1] + 3
        self.max_reviews = int(self.cfg.review_capacity * self.cfg.episode_len)

    # ------------------------------------------------------------------
    def reset(self):
        self.order = self.rng.choice(len(self.X), size=self.cfg.episode_len, replace=False)
        self.t = 0
        self.capital = self.cfg.initial_capital
        self.reviews_left = self.max_reviews
        return self._state()

    @property
    def current_idx(self) -> int:
        return int(self.order[self.t])

    def _state(self):
        x = self.X[self.current_idx]
        ctx = np.array([
            self.capital / self.cfg.initial_capital,          # salud financiera del banco
            self.t / self.cfg.episode_len,                    # avance de la jornada
            self.reviews_left / max(self.max_reviews, 1),     # capacidad de revisión restante
        ], dtype=np.float32)
        return np.concatenate([x, ctx])

    def _decision_reward(self, approve: bool, y: int, e: float) -> float:
        c = self.cfg
        if approve:
            return c.margin * e if y == 0 else -c.lgd * e
        return -c.reject_good_cost * e if y == 0 else 0.0

    def step(self, action: int):
        c = self.cfg
        i = self.current_idx
        y, e = int(self.y[i]), float(self.exposure[i])
        reviewed, approved = False, False

        if action == APPROVE:
            approved = True
            r = self._decision_reward(True, y, e)
        elif action == REJECT:
            r = self._decision_reward(False, y, e)
        else:  # REVIEW
            if self.reviews_left > 0:
                self.reviews_left -= 1
                reviewed = True
                correct = self.rng.random() < c.review_accuracy
                signal_good = (y == 0) == correct          # el analista dice "buen cliente"
                approved = bool(signal_good)
                r = -c.review_cost + self._decision_reward(approved, y, e)
            else:  # sin capacidad: la solicitud queda sin atender (equivale a rechazo) + penalización
                r = -c.review_cost + self._decision_reward(False, y, e)

        self.capital += r
        self.t += 1
        bankrupt = self.capital <= 0
        if bankrupt:
            r -= c.bankrupt_penalty
        done = bankrupt or self.t >= c.episode_len
        info = {"y": y, "exposure": e, "approved": approved, "reviewed": reviewed,
                "bankrupt": bankrupt, "action": action}
        next_state = None if done else self._state()
        return next_state, float(r), done, info


# ----------------------------------------------------------------------
# Agente DQN (Mnih et al., 2015): red Q + red objetivo + memoria de repetición
# ----------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int):
        self.s = np.zeros((capacity, state_dim), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros((capacity, state_dim), dtype=np.float32)
        self.d = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.ptr, self.size = capacity, 0, 0

    def push(self, s, a, r, s2, d):
        self.s[self.ptr], self.a[self.ptr], self.r[self.ptr], self.d[self.ptr] = s, a, r, d
        self.s2[self.ptr] = s2 if s2 is not None else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, rng):
        idx = rng.integers(0, self.size, size=batch)
        return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]), torch.from_numpy(self.r[idx]),
                torch.from_numpy(self.s2[idx]), torch.from_numpy(self.d[idx]))


@dataclass
class DQNConfig:
    gamma: float = 0.95
    lr: float = 1e-3
    batch_size: int = 128
    buffer_size: int = 50_000
    warmup: int = 2_000            # transiciones aleatorias antes de entrenar
    target_update: int = 1_000     # pasos entre copias a la red objetivo
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 60_000
    hidden: int = 128
    train_every: int = 1


class DQNAgent:
    def __init__(self, state_dim: int, n_actions: int, cfg: DQNConfig | None = None, seed: int = 0):
        self.cfg = cfg or DQNConfig()
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions
        self.q = QNetwork(state_dim, n_actions, self.cfg.hidden)
        self.q_target = QNetwork(state_dim, n_actions, self.cfg.hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.cfg.lr)
        self.buffer = ReplayBuffer(self.cfg.buffer_size, state_dim)
        self.steps = 0

    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.steps / c.eps_decay_steps)
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def act(self, state, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            return int(self.q(torch.from_numpy(state).unsqueeze(0)).argmax(1).item())

    def q_values(self, states) -> np.ndarray:
        with torch.no_grad():
            return self.q(torch.as_tensor(np.asarray(states, dtype=np.float32))).numpy()

    def learn(self):
        c = self.cfg
        if self.buffer.size < max(c.warmup, c.batch_size):
            return None
        s, a, r, s2, d = self.buffer.sample(c.batch_size, self.rng)
        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # Objetivo de Bellman: y = r + gamma * max_a' Q_target(s', a')  (0 si s' es terminal)
            target = r + c.gamma * (1 - d) * self.q_target(s2).max(1).values
        loss = nn.functional.smooth_l1_loss(q_sa, target)   # pérdida de Huber
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        return float(loss.item())


def train_dqn(env: CreditEnv, agent: DQNAgent, episodes: int, log_every: int = 50):
    """Entrena el agente y devuelve el historial por episodio."""
    hist = {k: [] for k in ["reward", "length", "epsilon", "loss", "bankrupt",
                            "approve", "reject", "review", "approved_default_rate"]}
    for ep in range(episodes):
        s = env.reset()
        done, total, losses = False, 0.0, []
        counts = np.zeros(3)
        n_appr, n_appr_bad = 0, 0
        while not done:
            a = agent.act(s)
            s2, r, done, info = env.step(a)
            agent.buffer.push(s, a, r, s2, float(done))
            agent.steps += 1
            if agent.steps % agent.cfg.train_every == 0:
                l = agent.learn()
                if l is not None:
                    losses.append(l)
            if agent.steps % agent.cfg.target_update == 0:
                agent.q_target.load_state_dict(agent.q.state_dict())
            counts[a] += 1
            if info["approved"]:
                n_appr += 1
                n_appr_bad += info["y"]
            total += r
            s = s2
        n = counts.sum()
        hist["reward"].append(total)
        hist["length"].append(int(n))
        hist["epsilon"].append(agent.epsilon())
        hist["loss"].append(float(np.mean(losses)) if losses else np.nan)
        hist["bankrupt"].append(bool(info["bankrupt"]))
        hist["approve"].append(counts[0] / n)
        hist["reject"].append(counts[1] / n)
        hist["review"].append(counts[2] / n)
        hist["approved_default_rate"].append(n_appr_bad / n_appr if n_appr else np.nan)
        if log_every and (ep + 1) % log_every == 0:
            print(f"episodio {ep + 1:4d} | recompensa media(últ. {log_every}) = "
                  f"{np.mean(hist['reward'][-log_every:]):7.2f} | eps = {agent.epsilon():.3f}")
    return hist


def evaluate_policy(env: CreditEnv, policy, n_episodes: int = 200):
    """Evalúa una política `policy(env, state) -> acción` y devuelve métricas agregadas."""
    rewards, bankrupt, counts = [], 0, np.zeros(3)
    appr, appr_bad, rejected_good, total_good, total_bad, caught_bad = 0, 0, 0, 0, 0, 0
    for _ in range(n_episodes):
        s, done, tot = env.reset(), False, 0.0
        while not done:
            a = policy(env, s)
            s, r, done, info = env.step(a)
            tot += r
            counts[a] += 1
            y = info["y"]
            total_good += 1 - y
            total_bad += y
            if info["approved"]:
                appr += 1
                appr_bad += y
            else:
                rejected_good += 1 - y
                caught_bad += y
        rewards.append(tot)
        bankrupt += info["bankrupt"]
    n = counts.sum()
    return {
        "recompensa_media": float(np.mean(rewards)),
        "recompensa_std": float(np.std(rewards)),
        "tasa_quiebra": bankrupt / n_episodes,
        "pct_aprobar": counts[0] / n,
        "pct_rechazar": counts[1] / n,
        "pct_revisar": counts[2] / n,
        "tasa_aprobacion_final": appr / n,
        "tasa_incumplimiento_aprobados": appr_bad / appr if appr else float("nan"),
        "malos_detectados": caught_bad / total_bad if total_bad else float("nan"),
        "buenos_rechazados": rejected_good / total_good if total_good else float("nan"),
        "rewards": rewards,
    }

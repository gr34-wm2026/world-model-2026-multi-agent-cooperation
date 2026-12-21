"""Compact LeWorldModel and discrete CEM planner for local RGB observations."""

import torch
from torch import nn
import torch.nn.functional as F


HISTORY = 3
DIM = 32
DEFAULT_HORIZON = 10


def training_device(choice):
    if choice == "auto":
        choice = "mps" if torch.backends.mps.is_available() else "cpu"
    if choice == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Use --device cpu or auto.")
    return torch.device(choice)


def sigreg(z, projections=64):
    """Match random projections to N(0, 1) across the batch at each time."""
    directions = F.normalize(torch.randn(z.size(-1), projections, device=z.device), dim=0)
    t = torch.linspace(0, 3, 17, device=z.device)
    phi = torch.exp(-0.5 * t.square())
    phase = (z @ directions).unsqueeze(-1) * t
    error = (phase.cos().mean(0) - phi).square() + phase.sin().mean(0).square()
    return 2 * z.size(0) * torch.trapezoid(error * phi, t).mean()


class ConditionalBlock(nn.Module):
    """Causal attention and feed-forward layers with action-conditioned AdaLN-Zero."""

    def __init__(self):
        super().__init__()
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(DIM, 6 * DIM))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.attention = nn.MultiheadAttention(DIM, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(DIM, DIM * 4), nn.GELU(), nn.Linear(DIM * 4, DIM))
        self.register_buffer("mask", torch.ones(HISTORY, HISTORY, dtype=torch.bool).triu(1))

    def forward(self, x, actions):
        shift, scale, gate, shift2, scale2, gate2 = self.modulation(actions).chunk(6, -1)
        h = F.layer_norm(x, (DIM,)) * (1 + scale) + shift
        mask = self.mask[:x.size(1), :x.size(1)]
        x = x + gate * self.attention(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + gate2 * self.mlp(F.layer_norm(x, (DIM,)) * (1 + scale2) + shift2)


class LeWorldModel(nn.Module):
    def __init__(self, rgb_shape, num_actions, gamma=0.95, use_value=False):
        super().__init__()
        height, width, channels = rgb_shape
        self.num_actions = num_actions
        self.patch = nn.Conv2d(channels, DIM, kernel_size=8, stride=8)
        self.position = nn.Parameter(torch.randn(1, (height // 8) * (width // 8), DIM) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(DIM, 4, DIM * 4, dropout=0,
                                                  activation="gelu", batch_first=True)
        self.projector = nn.Sequential(nn.Linear(DIM, DIM * 2), nn.BatchNorm1d(DIM * 2),
                                       nn.GELU(), nn.Linear(DIM * 2, DIM))
        self.time = nn.Parameter(torch.randn(1, HISTORY, DIM) * 0.02)
        self.action_encoder = nn.Embedding(num_actions, DIM)
        self.blocks = nn.ModuleList([ConditionalBlock() for _ in range(2)])
        self.pred_proj = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM * 2),
                                       nn.GELU(), nn.Linear(DIM * 2, DIM))
        # Estimate immediate reward for every discrete action from the current latent.
        self.reward = nn.Sequential(nn.Linear(DIM, DIM * 2), nn.GELU(), nn.Linear(DIM * 2, num_actions))
        nn.init.constant_(self.reward[-1].bias, -4)
        # Older reward-only models use a fixed discount and no terminal critic.
        self.gamma = gamma
        self.value = None if not use_value else nn.Sequential(
            nn.Linear(DIM, DIM * 2), nn.GELU(), nn.Linear(DIM * 2, 1)
        )

    def encode(self, rgb):
        x = self.patch(rgb.permute(0, 3, 1, 2).float() / 255)
        tokens = x.flatten(2).transpose(1, 2) + self.position
        return self.projector(self.encoder(tokens).mean(1))

    def predict(self, z, actions):
        x = z + self.time[:, :z.size(1)]
        condition = self.action_encoder(actions)
        for block in self.blocks:
            x = block(x, condition)
        return self.pred_proj(x)

    def rollout(self, initial, actions):
        """Predict H future states using only the initial history and H+2 actions."""
        states = initial
        predicted = []
        for window in actions.unfold(1, HISTORY, 1).unbind(1):
            next_state = self.predict(states, window)[:, -1:]
            predicted.append(next_state)
            states = torch.cat((states[:, 1:], next_state), dim=1)
        return torch.cat(predicted, dim=1)

    def loss(self, frames, actions, rewards, returns=None):
        # Encode separately so future images cannot affect context BatchNorm.
        initial = self.encode(frames[:, :HISTORY].flatten(0, 1)).reshape(len(frames), HISTORY, DIM)
        targets = self.encode(frames[:, HISTORY:].flatten(0, 1)).reshape(len(frames), -1, DIM)
        future = self.rollout(initial, actions)
        prediction = F.mse_loss(future, targets)
        regularizer = sigreg(torch.cat((initial, targets), dim=1))

        # Reward for action a_t uses the state before that action, just as in CEM.
        before = torch.cat((initial[:, -1:], future[:, :-1]), dim=1)
        planned = actions[:, HISTORY - 1:]
        logits = self.reward(before).gather(-1, planned.unsqueeze(-1)).squeeze(-1)
        reward = F.binary_cross_entropy_with_logits(logits, rewards[:, HISTORY - 1:])
        total = prediction + 0.09 * regularizer + reward
        if self.value is None:
            return total, prediction, regularizer, reward

        # Train on the same predicted post-action states used at the CEM boundary.
        # G[t+1] excludes the reward already counted for action t.
        values = self.value(future.detach()).squeeze(-1)
        value_loss = F.smooth_l1_loss(values, returns[:, HISTORY:])
        return total + 0.1 * value_loss, prediction, regularizer, reward, value_loss


class LeWMAgent:
    """Plan independently for each player, sharing only model weights."""

    def __init__(self, model, horizon=DEFAULT_HORIZON, samples=24, iterations=2):
        if horizon < 1:
            raise ValueError("horizon must be positive")
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.horizon = horizon
        self.samples = samples
        self.iterations = iterations
        self.reset()

    def reset(self):
        self.states = None
        self.actions = None

    def scores(self, plans):
        players, samples, horizon = plans.shape
        states = self.states.repeat_interleave(samples, dim=0)
        actions = self.actions.repeat_interleave(samples, dim=0)
        scores = 0
        for step, action in enumerate(plans.flatten(0, 1).unbind(1)):
            actions = torch.cat((actions, action[:, None]), dim=1)[:, -HISTORY:]
            logits = self.model.reward(states[:, -1])
            scores = scores + self.model.gamma ** step * logits.gather(1, action[:, None]).sigmoid()
            if step + 1 < horizon or self.model.value is not None:
                predicted = self.model.predict(states, actions)[:, -1:]
                states = torch.cat((states, predicted), dim=1)[:, -HISTORY:]
        if self.model.value is not None:
            scores = scores + self.model.gamma ** horizon * self.model.value(states[:, -1])
        return scores.reshape(players, samples)

    @torch.inference_mode()
    def __call__(self, rgb):
        current = self.model.encode(torch.as_tensor(rgb, device=self.device))[:, None]
        players = len(rgb)
        if self.states is None:
            self.states = current
            self.actions = torch.empty(players, 0, dtype=torch.long, device=self.device)
        else:
            self.states = torch.cat((self.states, current), dim=1)[:, -HISTORY:]

        # Fit categorical distributions to the elite plans, then execute one step.
        n = self.model.num_actions
        probs = torch.full((players, self.horizon, n), 1 / n, device=self.device)
        for _ in range(self.iterations):
            draws = torch.multinomial(probs.flatten(0, 1), self.samples, replacement=True)
            plans = draws.reshape(players, self.horizon, self.samples).transpose(1, 2)
            indices = self.scores(plans).topk(max(1, self.samples // 4)).indices
            elite = plans.gather(1, indices.unsqueeze(-1).expand(-1, -1, self.horizon))
            probs = 0.1 * probs + 0.9 * F.one_hot(elite, n).float().mean(1)
        # Sample the fitted first-step distribution to avoid deterministic loops.
        chosen = torch.multinomial(probs[:, 0], 1)
        self.actions = torch.cat((self.actions, chosen), dim=1)[:, -(HISTORY - 1):]
        return chosen.flatten().tolist()

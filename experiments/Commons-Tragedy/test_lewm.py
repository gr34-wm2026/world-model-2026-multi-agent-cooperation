"""Checks for trajectory alignment, causal prediction and receding-horizon planning."""

import unittest

import torch

from lewm import DIM, HISTORY, LeWMAgent, LeWorldModel, training_device
from train_lewm import sample_batch


class LeWMTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = LeWorldModel((16, 16, 3), 8)

    def test_windows_keep_player_and_transition_alignment(self):
        episodes = []
        for offset in (0, 100):
            frames = torch.arange(80).reshape(40, 2) + offset
            episodes.append((frames, frames[:-1], frames[1:]))
        frames, actions, rewards = sample_batch(episodes, 32)
        self.assertEqual(frames.shape, (32, HISTORY + 30))
        self.assertTrue(torch.equal(actions, frames[:, :-1]))
        self.assertTrue(torch.equal(rewards, frames[:, 1:]))
        self.assertTrue((frames.diff() == 2).all())

    def test_thirtieth_target_and_reward_contribute_to_loss(self):
        self.model.eval()
        frames = torch.rand(2, HISTORY + 30, 16, 16, 3, requires_grad=True)
        actions = torch.randint(8, (2, HISTORY + 29))
        rewards = torch.zeros_like(actions, dtype=torch.float32, requires_grad=True)
        total, prediction, _, _ = self.model.loss(frames, actions, rewards)
        frame_grad = torch.autograd.grad(prediction, frames, retain_graph=True)[0]
        self.assertGreater(frame_grad[:, -1].abs().sum().item(), 0)
        total.backward()
        self.assertTrue(torch.all(rewards.grad[:, :HISTORY - 1] == 0))
        self.assertTrue(torch.all(rewards.grad[:, HISTORY - 1:] != 0))

    def test_rollout_uses_predictions_without_future_frames(self):
        self.model.eval()
        initial = torch.randn(2, HISTORY, DIM)
        actions = torch.randint(8, (2, HISTORY + 29))
        with torch.no_grad():
            future = self.model.rollout(initial, actions)
            self.assertEqual(future.shape, (2, 30, DIM))
            first = self.model.predict(initial, actions[:, :HISTORY])[:, -1:]
            second = self.model.predict(torch.cat((initial[:, 1:], first), 1),
                                        actions[:, 1:HISTORY + 1])[:, -1]
            torch.testing.assert_close(future[:, 1], second)

    def test_loss_and_causality_after_update(self):
        frames = torch.randint(256, (4, HISTORY + 1, 16, 16, 3), dtype=torch.uint8)
        actions = torch.randint(8, (4, HISTORY))
        rewards = torch.rand(4, HISTORY)
        optimizer = torch.optim.AdamW(self.model.parameters())
        loss, *_ = self.model.loss(frames, actions, rewards)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        optimizer.step()
        self.model.eval()
        z = torch.randn(4, HISTORY, DIM)
        before = self.model.predict(z, actions)
        actions[:, -1] = (actions[:, -1] + 1) % 8
        after = self.model.predict(z, actions)
        torch.testing.assert_close(before[:, :-1], after[:, :-1])
        self.assertFalse(torch.equal(before[:, -1], after[:, -1]))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Metal is unavailable")
    def test_mps_training_and_cpu_evaluation(self):
        device = training_device("auto")
        self.assertEqual(device.type, "mps")
        model = self.model.to(device)
        optimizer = torch.optim.AdamW(model.parameters())
        frames = torch.randint(256, (4, HISTORY + 30, 16, 16, 3), dtype=torch.uint8)
        actions = torch.randint(8, (4, HISTORY + 29), device=device)
        rewards = torch.rand(4, HISTORY + 29, device=device)
        loss, *_ = model.loss(frames.to(device), actions, rewards)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(LeWMAgent(model.cpu())(frames[:2, 0])), 2)

    def test_thirtieth_action_changes_plan_score(self):
        agent = LeWMAgent(self.model)
        self.assertEqual(agent.horizon, 30)
        agent.states = torch.zeros(2, 1, DIM)
        agent.actions = torch.empty(2, 0, dtype=torch.long)
        with torch.inference_mode():
            self.model.reward[-1].weight.zero_()
            self.model.reward[-1].bias[1] = 4
            plans = torch.zeros(2, 2, 30, dtype=torch.long)
            plans[:, 1, -1] = 1
            scores = agent.scores(plans)
            expected = 0.95 ** 29 * (torch.sigmoid(torch.tensor(4.)) - torch.sigmoid(torch.tensor(-4.)))
            torch.testing.assert_close(scores[:, 1] - scores[:, 0], expected.expand(2))

    def test_planning_uses_future_reward_and_resets_history(self):
        agent = LeWMAgent(self.model, horizon=2)
        rgb = torch.zeros(2, 16, 16, 3, dtype=torch.uint8)
        for _ in range(HISTORY + 1):
            actions = agent(rgb)
            self.assertEqual(len(actions), 2)
            self.assertTrue(all(0 <= action < 8 for action in actions))
        self.assertEqual(agent.states.shape, (2, HISTORY, DIM))
        with torch.no_grad():
            self.model.reward[-1].weight.zero_()
            self.model.reward[-1].bias[1] = 4
            plans = torch.tensor([[[0, 1], [0, 0]], [[0, 0], [0, 1]]])
            self.assertEqual(agent.scores(plans).argmax(1).tolist(), [0, 1])
        agent.reset()
        agent(rgb)
        self.assertEqual(agent.states.size(1), 1)
        self.assertEqual(agent.actions.size(1), 1)


if __name__ == "__main__":
    unittest.main()

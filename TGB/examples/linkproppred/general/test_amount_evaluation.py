import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch_geometric.data import TemporalData

import model_experiments as neural
import test_hyper_edgebank as bank


def events(amounts):
    ids = torch.arange(len(amounts))
    msg = torch.stack([torch.tensor(amounts, dtype=torch.float), ids.float() + 10], dim=1)
    return TemporalData(src=ids, dst=ids, prod=ids, t=ids, msg=msg)


class TestAmountEvaluation(unittest.TestCase):
    def prepare(self, future, days=-1):
        data = events([0, 2, 8, future, 16])
        data.t = torch.tensor([1, 2, 2, 2, 3])
        masks = SimpleNamespace(train_mask=data.src < 3, val_mask=data.src == 3, test_mask=data.src == 4)
        args = SimpleNamespace(num_train_days=days, use_inventory=True, batch_by_t=True)
        with patch.object(neural, 'MODEL_NAME', 'GRAPHMIXER', create=True):
            train, _, _ = neural.set_up_data(args, data, masks)
        return train.data

    def test_future_amounts_do_not_change_training(self):
        a = self.prepare(0.01)
        b = self.prepare(1000)
        torch.testing.assert_close(a.msg, b.msg)
        torch.testing.assert_close(a.amt, torch.tensor([0., 2., 8.]))
        logs = torch.tensor([2., 2., 8.]).log()
        torch.testing.assert_close(a.msg[:, 0], (logs - logs.mean()) / logs.std())

    def test_limited_days_preserve_training_mask(self):
        train = self.prepare(32, days=1)
        self.assertEqual(train.src.tolist(), [1, 2])
        torch.testing.assert_close(train.msg.mean(0), torch.zeros(2), atol=1e-6, rtol=0)

    def test_single_zero_training_amount(self):
        data = events([0, 2, 4])
        masks = SimpleNamespace(train_mask=data.src == 0, val_mask=data.src == 1, test_mask=data.src == 2)
        args = SimpleNamespace(num_train_days=-1, use_inventory=True, batch_by_t=True)
        with patch.object(neural, 'MODEL_NAME', 'GRAPHMIXER', create=True):
            neural.set_up_data(args, data, masks)
        self.assertTrue(torch.isfinite(data.msg).all())
        torch.testing.assert_close(data.msg[0], torch.zeros(2))
        self.assertEqual(neural.AMT_STD.item(), 1.)

    def test_global_amount_rmse(self):
        data = events([0, 0, 3])
        batches = [data[:2], data[2:]]
        evaluator = Mock()
        evaluator.eval.return_value = {'mrr': 0.5}

        def predict(batch, *args, **kwargs):
            return torch.zeros(batch.num_events, 4), torch.zeros(batch.num_events, 1), 0

        with patch.object(neural, 'MODEL_NAME', 'GRAPHMIXER', create=True), \
                patch.object(neural, 'get_y_pred_for_batch', predict):
            result = neural.test({'amount_pred': torch.nn.Identity()}, Mock(), data, batches,
                                 None, evaluator, torch.device('cpu'))
        self.assertAlmostEqual(result['amount_pred'], math.sqrt(3))

        sampler = Mock()
        sampler.query_batch.side_effect = lambda src, *a, **kw: [[[0, 0, 0]] * 3] * len(src)
        predictor = Mock()
        predictor.predict.side_effect = lambda src, *a, **kw: (torch.zeros(len(src)), torch.zeros(len(src)))
        _, rmse = bank.test_edgebank(batches, sampler, 'test', evaluator, 'mrr', predictor, ns_samples=1)
        self.assertAlmostEqual(rmse, math.sqrt(3))

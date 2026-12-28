import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import model_experiments as experiments


def parse(*options):
    with patch.object(sys, 'argv', ['model_experiments.py', *options]):
        return experiments.parse_args()


class TestModelSetup(unittest.TestCase):
    def test_graphmixer_channels(self):
        args, defaults, _ = parse('--model', 'graphmixer', '--num_channels', '24')
        self.assertEqual(defaults.num_channels, 10)
        self.assertEqual(args.num_channels, 24)

    def test_invalid_option(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            parse('--num_channels', 'not-an-integer')
        self.assertEqual(exc.exception.code, 2)

    def test_event_order(self):
        events = torch.arange(12).reshape(3, 4)
        for x in (events[:, 0], events[:, :1], events):
            expected = x[[0, 0, 1, 1, 2, 2]]
            self.assertTrue(torch.equal(experiments.repeat_tensor(x, 2), expected))

    def test_link_only_batch(self):
        args, _, _ = parse('--model', 'graphmixer', '--skip_amount')
        data = SimpleNamespace(src=torch.tensor([0]), dst=torch.tensor([1]),
                               prod=torch.tensor([4]), t=torch.tensor([1]), msg=torch.ones(1, 1))
        cpu = torch.device('cpu')
        neighbors = experiments.LastNeighborLoaderGraphmixer(
            6, args.num_neighbors, args.time_gap, 1, cpu)
        with patch.object(experiments, 'MODEL_NAME', 'GRAPHMIXER', create=True):
            model, _ = experiments.set_up_model(args, data, cpu, num_firms=4, num_products=2)
            links, amount, _ = experiments.get_y_pred_for_batch(
                data, model, neighbors, data, cpu, ns_samples=2, num_firms=4, num_products=2)
        self.assertEqual(links.shape, (1, 7))
        self.assertIsNone(amount)

    def test_amount_decoder_parameters(self):
        data = SimpleNamespace(msg=torch.ones(3, 1))
        for name in ('tgnpl', 'graphmixer'):
            for skip in (False, True):
                with self.subTest(model=name, skip=skip):
                    flags = ['--skip_amount'] if skip else []
                    args, _, _ = parse('--model', name, *flags)
                    with patch.object(experiments, 'MODEL_NAME', name.upper(), create=True):
                        model, optimizer = experiments.set_up_model(
                            args, data, torch.device('cpu'), num_firms=4, num_products=2)
                    self.assertEqual('amount_pred' in model, not skip)
                    enrolled = [id(p) for g in optimizer.param_groups for p in g['params']]
                    expected = {id(p) for module in model.values() for p in module.parameters()}
                    self.assertCountEqual(enrolled, expected)

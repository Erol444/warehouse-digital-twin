from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from labinputs.accelerate import backends, configure, _LiveSession


class LiveBackendTests(unittest.TestCase):
    @patch("labinputs.accelerate._session")
    def test_cpu_override_preserves_sessions(self, session):
        detector = SimpleNamespace(contact=object(), reid=object())
        configure(detector, "cpu")
        session.assert_not_called()
        self.assertEqual(backends(detector), {"contact": "cpu", "osnet": "cpu"})

    @patch("labinputs.accelerate._session")
    @patch(
        "labinputs.accelerate.ort.get_available_providers",
        return_value=["CoreMLExecutionProvider"],
    )
    @patch("labinputs.accelerate.platform.machine", return_value="arm64")
    def test_auto_pads_and_preserves_order(self, machine, providers, session):
        def run(outputs, inputs):
            crop = inputs["crop"]
            self.assertEqual(crop.shape, (16, 3, 96, 64))
            return [np.repeat(crop[:, :1, 0, 0], 512, axis=1)]

        session.return_value.run.side_effect = run
        detector = SimpleNamespace(contact=object(), reid=MagicMock())
        configure(detector, "auto")
        self.assertEqual(backends(detector), {"contact": "cpu", "osnet": "coreml"})
        crops = np.broadcast_to(
            np.arange(19, dtype="f")[:, None, None, None], (19, 3, 96, 64)
        )
        observed = detector.reid.run(None, {"crop": crops})[0]
        self.assertEqual(session.return_value.run.call_count, 2)
        self.assertEqual(observed.shape, (19, 512))
        np.testing.assert_array_equal(observed[:, 0], np.arange(19))

    @patch("labinputs.accelerate._session", side_effect=RuntimeError)
    def test_initialization_failure(self, session):
        cpu = MagicMock()
        with self.assertWarnsRegex(RuntimeWarning, "using CPU"):
            model = _LiveSession("contact", cpu)
        self.assertIs(model.run(None, {}), cpu.run.return_value)
        cpu.run.assert_called_once_with(None, {})

    @patch("labinputs.accelerate._session")
    def test_runtime_failure_is_not_retried(self, session):
        cpu = MagicMock()
        session.return_value.run.side_effect = RuntimeError
        model = _LiveSession("contact", cpu)
        with self.assertWarnsRegex(RuntimeWarning, "using CPU"):
            self.assertIs(model.run(None, {}), cpu.run.return_value)
        self.assertIs(model.run(None, {}), cpu.run.return_value)
        session.return_value.run.assert_called_once()
        self.assertEqual(cpu.run.call_count, 2)

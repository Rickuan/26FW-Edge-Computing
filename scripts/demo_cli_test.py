"""Tests for the single-image demo's presentation and request contract."""
import base64
import io
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from scripts.demo_cli import infer_sample, run, select_sample, show_prediction


class DemoTests(unittest.TestCase):
    def test_complete_demo_with_local_doubles(self):
        dataset = Mock()
        dataset.load_test_subset.return_value = {"images": np.zeros((1, 1, 28, 28)), "labels": [0]}
        dataset.label_to_char.return_value = "A"
        dataset.render_ascii_image.return_value = ".#."
        runner = MagicMock()
        scores = np.arange(26.)
        runner._compute_plain_poly_reference.return_value = [scores]
        runner._register_he_session.return_value = ("session", 100)
        client = runner._build_http_client.return_value.__enter__.return_value
        client.post.return_value.json.return_value = {"edge_compute_ms": 1, "logits_ciphertext_b64": "YQ=="}
        crypto = Mock()
        crypto.encrypt_image.return_value = b"abc", 64
        crypto.decrypt_logits.return_value = scores
        modules = {"src.client": SimpleNamespace(run_client=runner), "src.cloud.dataset": dataset,
                   "src.he.client_crypto": SimpleNamespace(CKKSContextManager=lambda: crypto)}
        args = SimpleNamespace(url="https://localhost", subset="subset", index=0,
                               weights="weights", ca_cert="cert", timeout=5)
        with patch.dict(sys.modules, modules), redirect_stdout(io.StringIO()) as output:
            run(args)
        runner._preflight_health.assert_called_once_with(client, args.url, args.weights)
        runner._register_he_session.assert_called_once_with(client, args.url, crypto)
        self.assertIn("true letter: A\n.#.", output.getvalue())
        self.assertIn("Prediction: Z | plain_poly: Z | match: True", output.getvalue())

    def test_preview_matches_uploaded_ciphertext(self):
        raw = bytes(range(128))
        crypto = Mock()
        crypto.encrypt_image.return_value = raw, 64
        crypto.decrypt_logits.return_value = list(range(26))
        client = Mock()
        client.post.return_value.request.content = b"request body"
        client.post.return_value.content = b"response body"
        client.post.return_value.json.return_value = {
            "edge_compute_ms": 2, "logits_ciphertext_b64": base64.b64encode(b"reply").decode(),
        }
        with redirect_stdout(io.StringIO()) as output:
            notify = Mock()
            result = infer_sample(client, "https://localhost", "demo", crypto, "image", notify)
        fields = next(call.kwargs for call in notify.call_args_list if call.args == ("decrypt",))
        self.assertEqual((fields["upload_bytes"], fields["download_bytes"]), (12, 13))
        url, = client.post.call_args.args
        sent = client.post.call_args.kwargs["json"]
        self.assertEqual(url, "https://localhost/infer/he")
        self.assertEqual(sent["session_id"], "demo")
        self.assertEqual(sent["windows_nb"], 64)
        self.assertEqual(base64.b64decode(sent["ciphertext_b64"]), raw)
        self.assertIn(raw[:64].hex(), output.getvalue().splitlines())
        crypto.encrypt_image.assert_called_once_with("image")
        crypto.decrypt_logits.assert_called_once_with(b"reply")
        self.assertEqual(result, list(range(26)))

    def test_selection_keeps_batch_dimension(self):
        subset = {"images": np.zeros((2, 1, 28, 28)), "labels": [0, 4]}
        batch, label = select_sample(subset, 1)
        self.assertEqual((batch.shape, label), ((1, 1, 28, 28), 4))
        for invalid in (-1, 2):
            with self.assertRaises(ValueError):
                select_sample(subset, invalid)

    def test_prediction_and_logit_error(self):
        scores = np.arange(26.) + 1000
        with redirect_stdout(io.StringIO()) as output:
            show_prediction(scores, scores + .25)
        self.assertIn("Z 63.21%, Y 23.25%, X 8.55%", output.getvalue())
        self.assertIn("match: True | max absolute logit error: 0.250000", output.getvalue())
        with self.assertRaises(ValueError):
            show_prediction(scores, [1])

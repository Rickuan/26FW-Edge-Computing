"""D2 web contracts without an external Edge or CKKS key generation."""
import json
import unittest
from threading import Event
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient

from scripts import demo_web
from scripts.demo_web import create_app


class WebDemoTests(unittest.TestCase):
    def test_m3_precedes_m4_for_same_image(self):
        images = torch.randn(2, 1, 28, 28)
        subset = {"images": images, "labels": [0, 1]}
        events = []
        def notify(stage, **data):
            events.append((stage, data))
        with patch.object(demo_web, "runner") as runner, patch.object(demo_web, "infer_sample") as encrypted, patch.object(demo_web, "CKKSContextManager"):
            import numpy as np
            scores = np.arange(26.)
            runner._compute_plain_poly_reference.return_value = [scores]
            runner._infer_single_plain_tls.return_value = scores, {"edge": .1, "e2e": 2.5}, 8532, 512
            runner._register_he_session.return_value = "test", 1000
            encrypted.return_value = scores
            demo_web.run_sample(subset, 1, notify)
        self.assertEqual([s for s, _ in events], ["preflight", "plain_send", "plain_done", "setup", "encrypt", "result"])
        self.assertEqual(events[2][1], dict(prediction="Z", upload_bytes=8532, download_bytes=512, edge_ms=.1, total_ms=2.5))
        np.testing.assert_array_equal(runner._infer_single_plain_tls.call_args.args[2], images[1, 0].numpy())
        torch.testing.assert_close(encrypted.call_args.args[4], images[1])

    def client(self, infer):
        subset = {"images": torch.zeros(1, 1, 28, 28), "labels": [24]}
        return TestClient(create_app(subset, infer))

    def test_sample_and_selection(self):
        with self.client(None) as client:
            row, = client.get("/api/samples").json()
            self.assertEqual(row, {"label": "Y", "pixels": [128] * 784})
            self.assertEqual(client.post("/api/run/1").status_code, 404)
            self.assertEqual(client.post("/api/run/0", headers={"origin": "http://other"}).status_code, 403)
            self.assertIn("密文推論展示台", client.get("/").text)

    def test_failure_then_retry(self):
        attempts = []

        def infer(subset, index, notify):
            notify("setup")
            attempts.append(index)
            if len(attempts) == 1:
                raise RuntimeError("Edge offline")
            notify("result", prediction="Y")

        with self.client(infer) as client:
            for expected in ("failed", "result"):
                events = list(map(json.loads, client.post("/api/run/0").text.splitlines()))
                self.assertEqual([e["stage"] for e in events], ["setup", expected])

    def test_one_active_request(self):
        from concurrent.futures import ThreadPoolExecutor
        entered, release = Event(), Event()

        def infer(subset, index, notify):
            entered.set()
            release.wait(5)
            notify("result")

        with self.client(infer) as client, ThreadPoolExecutor(1) as pool:
            first = pool.submit(client.post, "/api/run/0")
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(client.post("/api/run/0").status_code, 409)
            finally:
                release.set()
            self.assertEqual(first.result().status_code, 200)

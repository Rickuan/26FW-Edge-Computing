"""D2 web contracts without an external Edge or CKKS key generation."""
import json
import unittest
from threading import Event

import torch
from fastapi.testclient import TestClient

from scripts.demo_web import create_app


class WebDemoTests(unittest.TestCase):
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

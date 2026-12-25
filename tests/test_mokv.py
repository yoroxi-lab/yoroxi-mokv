"""Comprehensive unit and HTTP server E2E tests for yoroxi-mokv.

Runs with either `python -m unittest discover -s tests -v` or `pytest -v`.
"""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from mokv.chunker import ChunkConfig, chunk_text
from mokv.cli import main as cli_main
from mokv.engine import MockMoKVEngine
from mokv.format import (
    MAGIC,
    MemoryLayerKV,
    MemorySnapshot,
    QuantFormat,
    compute_model_identify,
    deserialize_mokv,
    inspect_mokv_file,
    serialize_mokv,
    shift_rope_keys,
)
from mokv.router import MoKVRouter, MoKVRouterConfig, RouterDecodeState
from mokv.server import create_mokv_server
from mokv.store import ShardedMoKVStore


class TestMoKV(unittest.TestCase):
    def test_format_roundtrip_all_quants(self) -> None:
        rng = np.random.default_rng(7)
        k = rng.standard_normal((2, 8, 64)).astype(np.float32) * 0.5
        v = rng.standard_normal((2, 8, 64)).astype(np.float32) * 0.5
        km = rng.standard_normal((8, 16)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for fmt, tol in (
                (QuantFormat.FP16, 2e-3),
                (QuantFormat.INT8_PER_ROW, 3e-2),
                (QuantFormat.INT4_G32, 2e-1),
            ):
                mid = compute_model_identify("qwen4", "w1", "h2_d64", [0], fmt)
                snap = MemorySnapshot(
                    model_identify=mid,
                    quant_format=fmt,
                    seq_len=8,
                    key_matrix=km,
                    kv_layers=[MemoryLayerKV(layer_id=0, k=k, v=v)],
                )
                raw = serialize_mokv(snap)
                self.assertEqual(raw[:8], MAGIC)
                out = deserialize_mokv(raw, expected_model_identify=mid)
                self.assertIs(out.quant_format, fmt)
                self.assertEqual(out.seq_len, 8)
                self.assertLess(float(np.mean(np.abs(out.kv_layers[0].k - k))), tol)
                self.assertLess(float(np.mean(np.abs(out.kv_layers[0].v - v))), tol)

                f = tmp_path / f"sample_{fmt.short_name}.mokv"
                f.write_bytes(raw)
                info = inspect_mokv_file(f)
                self.assertEqual(info["quant_format"], fmt.short_name)
                self.assertEqual(info["n_layers"], 1)
                self.assertEqual(info["layers"][0]["head_dim"], 64)

    def test_rope_shift_orthogonality(self) -> None:
        rng = np.random.default_rng(11)
        k = rng.standard_normal((2, 6, 64)).astype(np.float32)
        inv_freq = 1.0 / (10000.0 ** (np.arange(0, 64, 2) / 64.0))
        k1 = shift_rope_keys(k, 13, inv_freq)
        k2 = shift_rope_keys(k1, -13, inv_freq)
        self.assertLess(float(np.max(np.abs(k2 - k))), 1e-5)

    def test_store_superseding_and_export_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eng = MockMoKVEngine(store_dir=tmp_path / "store", supersede_jaccard=0.70)
            v1 = "struct NetCfg { uint16_t max_frame_bytes = 4464; uint32_t heartbeat_ms = 2500; bool tls = true; };"
            v2 = "struct NetCfg { uint32_t max_frame_bytes = 8192; uint32_t heartbeat_ms = 2500; bool tls = true; };"

            r1 = eng.remember(v1, source="net.hpp")
            self.assertEqual(len(r1.stored_ids), 1)
            self.assertEqual(len(r1.superseded), 0)

            r2 = eng.remember(v2, source="net.hpp")
            self.assertEqual(len(r2.stored_ids), 1)
            self.assertEqual(len(r2.superseded), 1)
            self.assertEqual(r2.superseded[0].mem_id, r1.stored_ids[0])
            self.assertEqual(len(eng.store.list_ids()), 1)

            jsonl = tmp_path / "export.jsonl"
            self.assertEqual(eng.store.export_jsonl(jsonl), 1)

            eng2 = MockMoKVEngine(
                store_dir=tmp_path / "store",
                model_name="other-model-v2",
                quant_format=QuantFormat.INT8_PER_ROW,
            )
            self.assertNotEqual(eng2.model_identify, eng.model_identify)
            for rec in ShardedMoKVStore.iter_export_jsonl(jsonl):
                eng2.remember(rec["text"], source=rec["source"], chunk=False)
            self.assertEqual(len(eng2.store.list_ids()), 1)

    def test_router_mmr_and_hysteresis(self) -> None:
        cfg = MoKVRouterConfig(
            top_k=2,
            mmr_overlap=0.60,
            hyst_z=0.65,
            switch_margin=0.04,
            grace_steps=2,
            time_bonus=0.04,
            min_raw=0.10,
            min_margin=0.01,
        )
        router = MoKVRouter(cfg)
        router.add_expert("v1", [10, 11, 12, 13, 14, 100], timestamp=1.0)
        router.add_expert("v2", [10, 11, 12, 13, 14, 200], timestamp=2.0)
        for i in range(8):
            base = 30 + i * 10
            router.add_expert(f"d{i}", list(range(base, base + 6)), timestamp=1.0)

        state = RouterDecodeState()
        dec = router.route([10, 11, 12, 13, 14], state=state)
        self.assertEqual(dec.selected_ids, ["v2"])
        v1_cand = next(c for c in dec.candidates if c.mem_id == "v1")
        self.assertEqual(v1_cand.mmr_rejected_by, "v2")

        dec_dip = router.route([999, 998], state=state)
        self.assertTrue(dec_dip.abstained)
        self.assertEqual(state.active_ids, ["v2"])
        self.assertEqual(state.empty_streak, 1)

    def test_chunker_block_separator_and_write_gate(self) -> None:
        raw = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|yoroxi_block|>struct Foo { int alpha = 42; int beta = 99; };"
            "<|yoroxi_block|>ok"
            "<|yoroxi_block|>token=sk-1234567890abcdefghijklmnop"
        )
        chunks = chunk_text(raw, source="prompt", config=ChunkConfig())
        self.assertTrue(any("struct Foo" in c.text for c in chunks))
        self.assertFalse(any("sk-123456" in c.text for c in chunks))
        self.assertFalse(any(c.text.strip().lower() == "ok" for c in chunks))

    def test_standalone_server_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = MockMoKVEngine(store_dir=Path(tmp) / "srv_store")
            srv = create_mokv_server(eng, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()

            base = f"http://127.0.0.1:{port}"

            def req(method: str, path: str, body: dict | None = None) -> dict:
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {"Content-Type": "application/json"} if data else {}
                r = urllib.request.Request(
                    base + path, data=data, headers=headers, method=method
                )
                with urllib.request.urlopen(r, timeout=10) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            try:
                health = req("GET", "/health")
                self.assertEqual(health["status"], "ok")

                models = req("GET", "/v1/models")
                self.assertEqual(models["data"][0]["id"], "mock-mokv-tiny")

                rem = req(
                    "POST",
                    "/v1/mokv/remember",
                    {
                        "text": "struct PacketHeader { uint16_t magic = 0x5A5A; uint32_t length = 1024; };",
                        "source": "packet.hpp",
                    },
                )
                self.assertEqual(len(rem["stored_ids"]), 1)
                mem_id = rem["stored_ids"][0]

                lst = req("GET", "/v1/mokv/list")
                self.assertEqual(lst["count"], 1)

                chat = req(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "mock-mokv-tiny",
                        "messages": [
                            {"role": "user", "content": "What is magic in PacketHeader?"}
                        ],
                    },
                )
                self.assertEqual(chat["object"], "chat.completion")
                self.assertIn(mem_id, chat["mokv"]["experts_used"])

                fg = req("POST", "/v1/mokv/forget", {"mem_id": mem_id})
                self.assertTrue(fg["deleted"])
                self.assertEqual(req("GET", "/v1/mokv/list")["count"], 0)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store = str(tmp_path / "cli_store")
            src = tmp_path / "sample.hpp"
            src.write_text(
                "struct StorageSpec { uint32_t page_bytes = 4096; uint16_t max_shards = 64; };",
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli_main(["remember", str(src), "--store", store, "--mock"]), 0)
                self.assertEqual(cli_main(["list", "--store", store]), 0)
                self.assertEqual(
                    cli_main(
                        [
                            "route-debug",
                            "What is page_bytes in StorageSpec?",
                            "--store",
                            store,
                            "--mock",
                        ]
                    ),
                    0,
                )
            self.assertIn("YES", buf.getvalue())

            exp = str(tmp_path / "out.jsonl")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(["export", "--store", store, "-o", exp]), 0)
            self.assertTrue(Path(exp).exists())

    def test_repl_harness_tools_and_folding(self) -> None:
        from mokv.repl import MoKVReplHarness

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            (ws / "cfg.hpp").write_text(
                "struct RingCfg { uint16_t watermark_q4 = 4464; };\n",
                encoding="utf-8",
            )
            eng = MockMoKVEngine(store_dir=Path(tmp) / "repl_store")
            harness = MoKVReplHarness(eng, workspace=ws, keep_recent_turns=1)

            ref_ls = harness.tool_ls(".")
            self.assertEqual(ref_ls.kind, "ls")
            ref_rd = harness.tool_read("cfg.hpp")
            self.assertEqual(ref_rd.kind, "file")
            ref_gr = harness.tool_grep("watermark_q4", ".")
            self.assertEqual(ref_gr.kind, "grep")

            # Prompt must NOT contain raw file body, only folded anchor
            msgs = harness._build_messages("What is watermark_q4 in RingCfg?")
            self.assertNotIn("4464", msgs[0]["content"])
            self.assertIn(ref_rd.ev_id, msgs[0]["content"])

            # Edit file -> immediately supersedes older .mokv
            ref_ed = harness.tool_edit("cfg.hpp", "4464", "8192")
            self.assertIn("edited", ref_ed.summary)
            self.assertIn("8192", (ws / "cfg.hpp").read_text(encoding="utf-8"))

            # Run 2 turns to verify old turn archives into .mokv
            out1 = harness.step("Inspect watermark_q4 in RingCfg")
            self.assertGreater(out1["folded_tokens"], 0)
            out2 = harness.step("Follow up question")
            self.assertEqual(len(harness.recent_turns), 1)
            self.assertTrue(any(e.kind == "turn" for e in harness.evidence))

    def test_content_token_filter_and_windowed_routing(self) -> None:
        from mokv.router import is_content_token

        # English & Japanese content-token rules
        self.assertTrue(is_content_token("VEX_PULL"))
        self.assertTrue(is_content_token("プロトコル"))
        self.assertTrue(is_content_token("書込"))
        self.assertTrue(is_content_token("ひらがな"))
        self.assertFalse(is_content_token(":"))
        self.assertFalse(is_content_token("42"))
        self.assertFalse(is_content_token("the"))
        self.assertFalse(is_content_token("の"))
        self.assertFalse(is_content_token("は"))
        self.assertFalse(is_content_token("です"))

        # Long-turn windowed max-pool with token_decoder & min_hits=3
        vocab = {
            1: "Zorax", 2: "VEX_PULL", 3: "sensor", 4: "register", 5: "slot",
            6: "KORA_SET", 7: "calibration", 8: "offset",
            9: "NUL_SWEEP", 10: "volatile", 11: "buffer",
            12: "MIRA_SEAL", 13: "staged", 14: "batch",
            20: ":", 21: "=", 22: "123", 23: "the", 24: "worker", 25: "disk",
            26: "queue", 27: "cpu", 28: "mem", 29: "host",
        }
        router = MoKVRouter(
            MoKVRouterConfig(top_k=1, min_raw=0.25, min_hits=3, step0_window=6, step0_stride=2),
            token_decoder=lambda tid: vocab.get(tid, f"tok{tid}"),
        )
        router.add_expert("e1", [1, 2, 3, 4, 5], namespace="ns")
        router.add_expert("e2", [1, 6, 7, 8, 5], namespace="ns")
        router.add_expert("e3", [1, 9, 10, 11], namespace="ns")
        router.add_expert("e4", [1, 12, 13, 14], namespace="ns")

        # Question at TOP followed by long unrelated log -> must still route e1!
        long_q = [1, 3, 4, 5, 2] + [20, 21, 22, 24, 25, 26, 27, 28, 29] * 6
        dec = router.route(long_q, namespace="ns", is_step0=True)
        self.assertEqual(dec.selected_ids, ["e1"])

        # Unrelated log only (even with punctuation/digits) -> must abstain!
        neg_q = [20, 21, 22, 24, 25, 26, 27, 28, 29] * 6
        dec_neg = router.route(neg_q, namespace="ns", is_step0=True)
        self.assertTrue(dec_neg.abstained)

    def test_atomic_parent_source_upsert(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = MockMoKVEngine(store_dir=Path(tmp) / "src_store")
            # Remember v1 with source="sensor_bus.hpp" across 2 chunks
            r1 = eng.remember(
                "struct FrameV1 { int scaled_delta_milli; };\n\n<|mokv_block|>\n\nenum BusV1 { kThermalLock };",
                namespace="proj_a",
                source="sensor_bus.hpp",
                chunk=True,
            )
            self.assertGreaterEqual(len(r1.stored_ids), 1)
            # Update to completely rewritten v2 (1 chunk) under same source -> ZERO zombie v1 chunks!
            r2 = eng.remember(
                "struct FrameV2 { int delta_micro_units; };",
                namespace="proj_a",
                source="sensor_bus.hpp",
                chunk=False,
            )
            self.assertEqual(len(r2.stored_ids), 1)
            remaining = eng.store.list_ids(namespace="proj_a")
            self.assertEqual(remaining, r2.stored_ids)

    def test_short_prompt_sliding_window_left_padding(self) -> None:
        """Verify non-MoKV sliding-window layers left-pad neutral zero slots when prefix_len < sw - 1."""
        try:
            import torch
            from transformers import PretrainedConfig
            from transformers.cache_utils import DynamicCache  # noqa: F401
        except ImportError:
            self.skipTest("torch/transformers not installed")

        from types import SimpleNamespace
        from mokv.engine import TransformersMoKVEngine

        eng = TransformersMoKVEngine.__new__(TransformersMoKVEngine)
        eng._torch = torch
        eng._kv_layer_set = set()  # lid=0 is a non-MoKV sliding-window layer
        eng._layer_inv_freqs = {}
        eng._inv_freq = np.ones((2,), dtype=np.float32)
        eng._turn_header_ids = []
        eng.kv_capacity = 512
        eng.model = SimpleNamespace(
            config=PretrainedConfig(
                num_hidden_layers=1,
                sliding_window=128,
                layer_types=["sliding_attention"],
            )
        )

        class _DummySnap:
            seq_len = 80
            kv_layers = []

        eng._get_snapshot = lambda mid: _DummySnap()

        prefix_len = 64
        pk = torch.ones((1, 2, prefix_len, 4), dtype=torch.float32)
        pv = torch.full((1, 2, prefix_len, 4), 2.0, dtype=torch.float32)
        cache, total_mem = eng._build_turn_cache([(pk, pv)], ["m1"], prefix_len=prefix_len)

        self.assertEqual(total_mem, 80)
        layer0 = cache.layers[0]
        # min(128 - 1, 64 + 80) == 127, matching DynamicSlidingWindowLayer.get_mask_sizes()
        self.assertEqual(layer0.keys.shape[2], 127)
        self.assertEqual(layer0.cumulative_length, 144)
        kv_len, _kv_off = layer0.get_mask_sizes(query_length=23)
        self.assertEqual(kv_len, 127 + 23)
        # Left 63 padded slots are zero; right 64 slots preserve prefix_kv values
        self.assertTrue(torch.all(layer0.values[:, :, :63, :] == 0.0).item())
        self.assertTrue(torch.all(layer0.values[:, :, 63:, :] == 2.0).item())


if __name__ == "__main__":
    unittest.main()

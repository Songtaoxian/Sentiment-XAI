"""核心数学语义、单次前向一致性、边界安全与 Flask API 回归测试。"""

import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from utils.attention_trace import (
    attention_rollout,
    head_entropy,
    pick_focus_token,
    trace_all_layers,
    trace_layer,
)
from utils.explain import merge_subwords
from utils.model_loader import load_model, model_is_cached
from utils.visualizer import plot_mechanism, plot_pipeline, plot_word_importance


class TestPureUtilities(unittest.TestCase):
    def test_merge_subwords_normal_and_empty(self):
        words, scores = merge_subwords(
            ["[CLS]", "un", "##believ", "##able", "cake", "[SEP]"],
            [0.2, 0.1, 0.2, 0.3, 0.3, 0.1],
        )
        self.assertEqual(words, ["unbelievable", "cake"])
        self.assertAlmostEqual(float(scores[0]), 1.0, places=6)
        self.assertAlmostEqual(float(scores[1]), 0.5, places=6)

        # 仅含特殊 token 时应安全返回空结果而非抛 ValueError
        empty_w, empty_s = merge_subwords(["[CLS]", "[SEP]"], [0.5, 0.5])
        self.assertEqual(empty_w, [])
        self.assertEqual(empty_s.size, 0)

    def test_head_entropy_single_token_safe(self):
        ent = head_entropy(np.ones((4, 1, 1), dtype=np.float64))
        self.assertEqual(ent.shape, (4,))
        self.assertTrue(np.allclose(ent, 0.0))

    def test_model_is_cached_requires_complete_snapshot(self):
        model_name = "demo/test-model"
        with tempfile.TemporaryDirectory() as tmp:
            snap = os.path.join(tmp, "models--demo--test-model", "snapshots", "abc123")
            os.makedirs(snap, exist_ok=True)
            # 空快照目录不应判定为已缓存
            self.assertFalse(model_is_cached(model_name, cache_root=tmp))

            # 仅存在 config.json 也不完整
            open(os.path.join(snap, "config.json"), "w", encoding="utf-8").close()
            self.assertFalse(model_is_cached(model_name, cache_root=tmp))

            # 补齐权重与分词器文件后应返回 True
            open(os.path.join(snap, "model.safetensors"), "w", encoding="utf-8").close()
            open(os.path.join(snap, "tokenizer_config.json"), "w", encoding="utf-8").close()
            self.assertTrue(model_is_cached(model_name, cache_root=tmp))

    def test_visualizer_memory_bytes_output(self):
        png_pipe = plot_pipeline(save_path=None)
        self.assertTrue(png_pipe.startswith(b"\x89PNG\r\n\x1a\n"))

        png_mech = plot_mechanism(
            ["[CLS]", "good", "[SEP]"],
            np.zeros((3, 3), dtype=np.float32),
            np.full((3, 3), 1 / 3, dtype=np.float32),
            title="unit test",
            save_path=None,
        )
        self.assertTrue(png_mech.startswith(b"\x89PNG\r\n\x1a\n"))

        png_words = plot_word_importance(["good"], {"A": [1.0]}, save_path=None)
        self.assertTrue(png_words.startswith(b"\x89PNG\r\n\x1a\n"))


class TestAttentionTraceAndWebAPI(unittest.TestCase):
    SAMPLE = "The cake tastes great but it is too expensive"

    @classmethod
    def setUpClass(cls):
        cls.model, cls.tokenizer = load_model()

    def test_trace_all_layers_parity_and_scaling_math(self):
        tr_all = trace_all_layers(self.model, self.tokenizer, self.SAMPLE)
        n_layers = tr_all["n_layers"]
        root_dk = math.sqrt(tr_all["head_dim"])

        for l in range(n_layers):
            layer_all = tr_all["layers"][l]
            layer_one = trace_layer(self.model, self.tokenizer, self.SAMPLE, layer=l)

            # 1 次全层前向与逐层前向的权重、打分、残差+LN 完全一致
            self.assertEqual(
                (layer_all["weights"] - layer_one["weights"]).abs().max().item(), 0.0
            )
            self.assertLess(layer_all["metrics"]["attn_weights_max_abs_diff"], 1e-5)
            self.assertLess(layer_all["metrics"]["residual_ln_max_abs_diff"], 1e-5)

            # 未缩放 raw_scores 与缩放后 scores 严格满足 S = S_raw / sqrt(d_k)
            diff_scale = (
                (layer_all["raw_scores"] / root_dk - layer_all["scores"])
                .abs()
                .max()
                .item()
            )
            self.assertLess(diff_scale, 1e-5)

        # 验证 Q[CLS] · K[focus] 与 raw_scores[0, h, 0, focus] 完全一致
        last_layer = tr_all["layers"][n_layers - 1]
        cls_last = tr_all["attn_layers"][-1].mean(axis=0)[0]
        focus = pick_focus_token(cls_last, len(tr_all["tokens"]))
        dots = (last_layer["qh"][0, :, 0, :] * last_layer["kh"][0, :, focus, :]).sum(-1)
        ref_raw = last_layer["raw_scores"][0, :, 0, focus]
        self.assertLess((dots - ref_raw).abs().max().item(), 1e-4)

        # rollout 输出行和为 1
        roll = attention_rollout(tr_all["attn_layers"])
        self.assertTrue(np.allclose(roll.sum(axis=-1), 1.0, atol=1e-5))

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            trace_all_layers(self.model, self.tokenizer, "\u200b")
        with self.assertRaises(ValueError):
            trace_all_layers(self.model, self.tokenizer, "good " * 140, max_tokens=128)

    def test_flask_api_endpoints_and_security(self):
        import web_app

        web_app.MODEL = self.model
        web_app.TOKENIZER = self.tokenizer
        client = web_app.app.test_client()

        # 健康检查
        r = client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["ok"])

        # 正常分析：检查逐层 metrics、未缩放/缩放标准差比值、Q[CLS]·K[focus] 一致性
        r = client.post("/api/analyze", json={"text": self.SAMPLE})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(len(data["layers"]), self.model.config.n_layers)

        root_dk = math.sqrt(data["head_dim"])
        focus_idx = data["focus"]["idx"]
        for l_idx, ly in enumerate(data["layers"]):
            self.assertIn("metrics", ly)
            self.assertLess(ly["metrics"]["attn_weights_max_abs_diff"], 1e-5)
            for h_idx in range(data["n_heads"]):
                self.assertAlmostEqual(
                    ly["cls_raw_std"][h_idx] / root_dk,
                    ly["cls_scaled_std"][h_idx],
                    places=2,
                )
                # Q[CLS]·K[focus] / sqrt(d_k) == scores[h][0][focus]
                self.assertAlmostEqual(
                    data["dot"][l_idx][h_idx] / root_dk,
                    ly["scores"][h_idx][0][focus_idx],
                    places=1,
                )

        # 懒生图接口可正常按需生成并返回 PNG
        for fig_key in ("heads", "layers", "words", "pipeline"):
            with client.get(data["figures"][fig_key]) as fr:
                self.assertEqual(fr.status_code, 200)
                self.assertTrue(fr.data.startswith(b"\x89PNG\r\n\x1a\n"))

        # 非法 aid 路径遍历校验应返回 400
        bad_fig = client.get("/api/figure/..%2F..%2Fetc/03_heads_grid.png")
        self.assertIn(bad_fig.status_code, (400, 404))
        bad_aid = client.get("/api/figure/not-valid-id!/03_heads_grid.png")
        self.assertEqual(bad_aid.status_code, 400)

        # 边界无实词输入返回 400 且中文 JSON 不被转义为 \uXXXX
        inv = client.post("/api/analyze", json={"text": "\u200b"})
        self.assertEqual(inv.status_code, 400)
        raw_inv = inv.data.decode("utf-8")
        self.assertNotIn("\\u", raw_inv)
        self.assertIn("有效文本", raw_inv)

        # 超长输入返回 400 且中文原文输出
        over = client.post("/api/analyze", json={"text": "good " * 140})
        self.assertEqual(over.status_code, 400)
        raw_over = over.data.decode("utf-8")
        self.assertNotIn("\\u", raw_over)
        self.assertIn("文本太长", raw_over)


if __name__ == "__main__":
    unittest.main()

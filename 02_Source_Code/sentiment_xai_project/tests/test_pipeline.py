"""OOP 架构、核心数学语义、单次前向一致性、因果遮蔽归因与 Flask API 回归测试。"""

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
    AttentionTracer,
    attention_rollout,
    head_entropy,
    pick_focus_token,
    trace_all_layers,
    trace_layer,
)
from utils.explain import (
    AttentionRolloutAttributor,
    BaseAttributor,
    GradientInputAttributor,
    LastLayerAttributor,
    OcclusionAttributor,
    align_subwords,
    merge_subwords,
)
from utils.model_loader import SentimentModelManager, load_model, model_is_cached
from utils.pipeline import SentimentXAIPipeline
from utils.schemas import AnalysisResult, TraceResult
from utils.visualizer import AttentionVisualizer


class _UniformDummyAttributor(BaseAttributor):
    """用于验证策略模式可插拔扩展性的测试子类。"""

    key = "uniform_dummy"
    name = "Dummy 均匀归因"
    description = "单元测试用自定义归因策略。"

    def compute_word_scores(self, trace, words, word_spans, model=None, tokenizer=None):
        ones = np.ones(len(words), dtype=np.float64)
        return ones, ones


class TestPureUtilitiesAndOOP(unittest.TestCase):
    def test_align_and_merge_subwords_normal_and_empty(self):
        tokens = ["[CLS]", "un", "##believ", "##able", "cake", "[SEP]"]
        words, spans = align_subwords(tokens)
        self.assertEqual(words, ["unbelievable", "cake"])
        self.assertEqual(spans, [(1, 4), (4, 5)])

        words_m, scores_m = merge_subwords(tokens, [0.2, 0.1, 0.2, 0.3, 0.3, 0.1])
        self.assertEqual(words_m, ["unbelievable", "cake"])
        self.assertAlmostEqual(float(scores_m[0]), 1.0, places=6)
        self.assertAlmostEqual(float(scores_m[1]), 0.5, places=6)

        # 仅含特殊 token 时应安全返回空结果而非抛 ValueError
        empty_w, empty_s = merge_subwords(["[CLS]", "[SEP]"], [0.5, 0.5])
        self.assertEqual(empty_w, [])
        self.assertEqual(empty_s.size, 0)

    def test_head_entropy_single_token_safe(self):
        ent = head_entropy(np.ones((4, 1, 1), dtype=np.float64))
        self.assertEqual(ent.shape, (4,))
        self.assertTrue(np.allclose(ent, 0.0))

    def test_model_manager_is_cached_requires_complete_snapshot(self):
        model_name = "demo/test-model"
        with tempfile.TemporaryDirectory() as tmp:
            mgr = SentimentModelManager(model_name=model_name, cache_root=tmp)
            snap = os.path.join(tmp, "models--demo--test-model", "snapshots", "abc123")
            os.makedirs(snap, exist_ok=True)
            self.assertFalse(mgr.is_cached())
            self.assertFalse(model_is_cached(model_name, cache_root=tmp))

            open(os.path.join(snap, "config.json"), "w", encoding="utf-8").close()
            self.assertFalse(mgr.is_cached())

            open(os.path.join(snap, "model.safetensors"), "w", encoding="utf-8").close()
            open(os.path.join(snap, "tokenizer_config.json"), "w", encoding="utf-8").close()
            self.assertTrue(mgr.is_cached())
            self.assertTrue(model_is_cached(model_name, cache_root=tmp))

    def test_visualizer_oop_memory_bytes_output(self):
        viz = AttentionVisualizer(dpi=100)
        png_pipe = viz.plot_pipeline(save_path=None)
        self.assertTrue(png_pipe.startswith(b"\x89PNG\r\n\x1a\n"))

        png_mech = viz.plot_mechanism(
            ["[CLS]", "good", "[SEP]"],
            np.zeros((3, 3), dtype=np.float32),
            np.full((3, 3), 1 / 3, dtype=np.float32),
            title="unit test",
            save_path=None,
        )
        self.assertTrue(png_mech.startswith(b"\x89PNG\r\n\x1a\n"))

        png_words = viz.plot_word_importance(
            ["good"], {"A": [1.0], "B": [0.5], "C": [0.8]}, save_path=None
        )
        self.assertTrue(png_words.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_attributor_abc_cannot_instantiate_directly(self):
        with self.assertRaises(TypeError):
            BaseAttributor()

    def test_figure_cache_store_validation(self):
        from web_app import FigureCacheStore

        self.assertTrue(FigureCacheStore.is_valid_aid("0123456789ab"))
        self.assertFalse(FigureCacheStore.is_valid_aid("../etc"))
        self.assertFalse(FigureCacheStore.is_valid_aid("not-valid-id"))
        self.assertTrue(FigureCacheStore.is_allowed_figure("03_heads_grid.png"))
        self.assertFalse(FigureCacheStore.is_allowed_figure("secret.png"))


class TestOOPPipelineAndWebAPI(unittest.TestCase):
    SAMPLE = "The cake tastes great but it is too expensive"

    @classmethod
    def setUpClass(cls):
        cls.model, cls.tokenizer = load_model()
        cls.manager = SentimentModelManager()
        cls.manager.set_loaded(cls.model, cls.tokenizer)
        cls.pipeline = SentimentXAIPipeline(model_manager=cls.manager)

    def test_attention_tracer_parity_and_scaling_math(self):
        tracer = AttentionTracer(self.model, self.tokenizer)
        tr_res = tracer.trace(self.SAMPLE)
        self.assertIsInstance(tr_res, TraceResult)
        self.assertEqual(tr_res.warnings, [])

        tr_legacy = trace_all_layers(self.model, self.tokenizer, self.SAMPLE)
        root_dk = math.sqrt(tr_res.head_dim)

        for l in range(tr_res.n_layers):
            lt = tr_res.get_layer(l)
            self.assertTrue(lt.metrics.is_verified())
            layer_one = trace_layer(self.model, self.tokenizer, self.SAMPLE, layer=l)

            self.assertEqual(
                (lt.weights - layer_one["weights"]).abs().max().item(), 0.0
            )
            self.assertEqual(
                (lt.weights - tr_legacy["layers"][l]["weights"]).abs().max().item(), 0.0
            )
            diff_scale = (lt.raw_scores / root_dk - lt.scores).abs().max().item()
            self.assertLess(diff_scale, 1e-5)

        # 验证 Q[CLS] · K[focus] 与 raw_scores[0, h, 0, focus] 完全一致
        focus = pick_focus_token(
            tr_res.attn_layers[-1].mean(axis=0)[0], tr_res.seq_len
        )
        self.assertEqual(focus, tr_res.focus_token_idx)
        last = tr_res.last_layer
        dots = (last.qh[0, :, 0, :] * last.kh[0, :, focus, :]).sum(-1)
        ref_raw = last.raw_scores[0, :, 0, focus]
        self.assertLess((dots - ref_raw).abs().max().item(), 1e-4)

        roll = attention_rollout(tr_res.attn_layers)
        self.assertTrue(np.allclose(roll.sum(axis=-1), 1.0, atol=1e-5))

    def test_pipeline_occlusion_causal_attribution_and_custom_strategy(self):
        res = self.pipeline.analyze(self.SAMPLE)
        self.assertIsInstance(res, AnalysisResult)
        self.assertEqual(res.trace.pred_label, "NEGATIVE")
        self.assertIn("last_layer", res.attributions)
        self.assertIn("rollout", res.attributions)
        self.assertIn("occlusion", res.attributions)
        self.assertIn("grad_input", res.attributions)

        occ = res.occlusion_attr
        self.assertIsNotNone(occ)
        self.assertIsNotNone(occ.raw_scores)
        self.assertEqual(len(occ.scores), len(res.words))

        grad = res.grad_input_attr
        self.assertIsNotNone(grad)
        self.assertIsNotNone(grad.raw_scores)
        self.assertEqual(len(grad.scores), len(res.words))
        # 验证梯度归因未在模型参数上残留梯度
        for p in self.model.parameters():
            self.assertIsNone(p.grad)

        # 因果合理性：虚词 'the' 的删词影响应远低于关键负面词 'expensive' / 'too'
        idx_the = res.words.index("the")
        idx_exp = res.words.index("expensive")
        idx_too = res.words.index("too")
        self.assertLess(abs(float(occ.raw_scores[idx_the])), 0.05)
        self.assertGreater(
            max(float(occ.raw_scores[idx_exp]), float(occ.raw_scores[idx_too])),
            abs(float(occ.raw_scores[idx_the])),
        )

        # 忠实度 Comprehensiveness 与 Sufficiency 均已计算
        for attr in res.attributions.values():
            self.assertIsNotNone(attr.comprehensiveness)
            self.assertIsNotNone(attr.sufficiency)
            self.assertTrue(len(attr.top_k_words) >= 1)

        # 验证策略模式可扩展性：注入自定义子类
        custom_pipe = SentimentXAIPipeline(
            model_manager=self.manager,
            attributors=[
                LastLayerAttributor(),
                AttentionRolloutAttributor(),
                OcclusionAttributor(),
                GradientInputAttributor(),
                _UniformDummyAttributor(),
            ],
        )
        custom_res = custom_pipe.analyze(self.SAMPLE)
        self.assertIn("uniform_dummy", custom_res.attributions)
        self.assertTrue(
            np.allclose(custom_res.attributions["uniform_dummy"].scores, 1.0)
        )

    def test_counterfactual_masking_flips_prediction(self):
        # 遮蔽 'but'(4) 与 'too'(7) 应使默认句从 NEGATIVE 翻转为 POSITIVE
        cf = self.pipeline.evaluate_counterfactual(self.SAMPLE, [4, 7])
        self.assertEqual(cf.orig_label, "NEGATIVE")
        self.assertEqual(cf.new_label, "POSITIVE")
        self.assertTrue(cf.flipped)
        self.assertGreater(cf.confidence_drop, 0.90)
        self.assertEqual(cf.masked_words, ["but", "too"])

        with self.assertRaises(ValueError):
            self.pipeline.evaluate_counterfactual(self.SAMPLE, [99])

    def test_high_unk_warning_for_chinese_input(self):
        res = self.pipeline.analyze("这个蛋糕很好吃但是太贵了")
        self.assertGreaterEqual(res.trace.unk_ratio, 0.5)
        self.assertTrue(len(res.trace.warnings) >= 1)
        self.assertIn("[UNK]", res.trace.warnings[0])

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.pipeline.analyze("\u200b")
        with self.assertRaises(ValueError):
            self.pipeline.analyze("good " * 140, max_tokens=128)

    def test_flask_web_service_endpoints_and_security(self):
        from web_app import SentimentXAIWebService

        web_service = SentimentXAIWebService(
            pipeline=SentimentXAIPipeline(model_manager=self.manager, max_tokens=128)
        )
        client = web_service.app.test_client()

        r = client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["ok"])

        r = client.post("/api/analyze", json={"text": self.SAMPLE})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(len(data["layers"]), self.model.config.n_layers)
        self.assertEqual(len(data["s_occ"]), len(data["words"]))
        self.assertEqual(len(data["s_occ_delta"]), len(data["words"]))
        self.assertEqual(len(data["s_grad"]), len(data["words"]))
        self.assertIn("occlusion", data["faithfulness"])
        self.assertIn("grad_input", data["faithfulness"])
        self.assertIsNotNone(data["faithfulness"]["occlusion"]["sufficiency"])
        self.assertEqual(data["warnings"], [])

        # 反事实 What-If 接口验证：遮蔽 'but'(4) 和 'too'(7) 应翻转预测
        cf_r = client.post(
            "/api/counterfactual",
            json={"text": self.SAMPLE, "masked_indices": [4, 7]},
        )
        self.assertEqual(cf_r.status_code, 200)
        cf_data = cf_r.get_json()
        self.assertTrue(cf_data["flipped"])
        self.assertEqual(cf_data["counterfactual"]["label"], "POSITIVE")

        # 非法 masked_indices 返回 400
        cf_bad = client.post(
            "/api/counterfactual",
            json={"text": self.SAMPLE, "masked_indices": "not-a-list"},
        )
        self.assertEqual(cf_bad.status_code, 400)

        root_dk = math.sqrt(data["head_dim"])
        focus_idx = data["focus"]["idx"]
        for l_idx, ly in enumerate(data["layers"]):
            self.assertLess(ly["metrics"]["attn_weights_max_abs_diff"], 1e-5)
            for h_idx in range(data["n_heads"]):
                self.assertAlmostEqual(
                    ly["cls_raw_std"][h_idx] / root_dk,
                    ly["cls_scaled_std"][h_idx],
                    places=2,
                )
                self.assertAlmostEqual(
                    data["dot"][l_idx][h_idx] / root_dk,
                    ly["scores"][h_idx][0][focus_idx],
                    places=1,
                )

        # 懒生图 4 个接口均返回有效 PNG（使用 with 关闭响应流，零 ResourceWarning）
        for fig_key in ("heads", "layers", "words", "pipeline"):
            with client.get(data["figures"][fig_key]) as fr:
                self.assertEqual(fr.status_code, 200)
                self.assertTrue(fr.data.startswith(b"\x89PNG\r\n\x1a\n"))

        # 中文输入应触发高 [UNK] 预警
        zh = client.post("/api/analyze", json={"text": "这个蛋糕很好吃但是太贵了"})
        self.assertEqual(zh.status_code, 200)
        zh_data = zh.get_json()
        self.assertGreaterEqual(zh_data["unk_ratio"], 0.5)
        self.assertTrue(len(zh_data["warnings"]) >= 1)

        # 非法 aid 路径遍历校验应返回 400/404
        bad_fig = client.get("/api/figure/..%2F..%2Fetc/03_heads_grid.png")
        self.assertIn(bad_fig.status_code, (400, 404))
        bad_aid = client.get("/api/figure/not-valid-id!/03_heads_grid.png")
        self.assertEqual(bad_aid.status_code, 400)

        # 边界无实词与超长输入返回 400 且中文 JSON 无 \uXXXX 转义
        inv = client.post("/api/analyze", json={"text": "\u200b"})
        self.assertEqual(inv.status_code, 400)
        raw_inv = inv.data.decode("utf-8")
        self.assertNotIn("\\u", raw_inv)
        self.assertIn("有效文本", raw_inv)

        over = client.post("/api/analyze", json={"text": "good " * 140})
        self.assertEqual(over.status_code, 400)
        raw_over = over.data.decode("utf-8")
        self.assertNotIn("\\u", raw_over)
        self.assertIn("文本太长", raw_over)


if __name__ == "__main__":
    unittest.main()

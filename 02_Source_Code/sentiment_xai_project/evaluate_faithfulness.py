"""30-Sentence Batch Faithfulness Benchmark for Sentiment-XAI.

Evaluates all four polymorphic attribution strategies (A: Last-Layer, B: Rollout,
C: Causal Occlusion, D: Gradient x Input) across 30 diverse English reviews
spanning 5 sentiment categories, reporting Mean +/- Std Comprehensiveness (higher
is better) and Sufficiency (lower is better).

Usage:
    python evaluate_faithfulness.py
    python evaluate_faithfulness.py --save-json output/faithfulness_benchmark_30.json
"""

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np

from utils.pipeline import SentimentXAIPipeline


BENCHMARK_REVIEWS: List[Tuple[str, str]] = [
    # 1. Strong Positive (6)
    ("Strong Positive", "This movie is an absolute masterpiece from start to finish"),
    ("Strong Positive", "The dessert was wonderfully rich and the waiter was super kind"),
    ("Strong Positive", "An unforgettable concert with breathtaking vocals and brilliant lighting"),
    ("Strong Positive", "The battery lasts forever and the screen looks remarkably crisp"),
    ("Strong Positive", "We loved every single dish at this cozy neighborhood restaurant"),
    ("Strong Positive", "Best textbook I have ever read clear concise and deeply insightful"),
    # 2. Strong Negative (6)
    ("Strong Negative", "The service was painfully slow and the food arrived freezing cold"),
    ("Strong Negative", "A complete waste of money with terrible acting and a boring plot"),
    ("Strong Negative", "The app crashes constantly and customer support never replies"),
    ("Strong Negative", "Dirty rooms loud hallways and an utterly rude front desk clerk"),
    ("Strong Negative", "The headphones broke within two days and sounded horribly muffled"),
    ("Strong Negative", "Disappointing lecture that was poorly organized and impossible to follow"),
    # 3. Mixed / Contrastive (6)
    ("Mixed Contrastive", "The cake tastes great but it is too expensive"),
    ("Mixed Contrastive", "Great cinematography though the storyline becomes dull and predictable"),
    ("Mixed Contrastive", "The hotel looks modern yet the air conditioning barely works"),
    ("Mixed Contrastive", "Shipping was fast however the keyboard feels cheap and flimsy"),
    ("Mixed Contrastive", "Started out promising and exciting but ended in total confusion"),
    ("Mixed Contrastive", "Although the price is steep the craftsmanship is genuinely superb"),
    # 4. Negation & Subtle Cues (6)
    ("Negation", "I would not recommend this camera to anyone looking for sharp photos"),
    ("Negation", "The plot is not terrible but it never quite becomes engaging"),
    ("Negation", "This coffee is not bad at all surprisingly smooth and aromatic"),
    ("Negation", "Nothing about this sequel feels fresh or worth the ticket price"),
    ("Negation", "I could not stop smiling during the heartwarming final chapter"),
    ("Negation", "The instructions were never clear and left us completely frustrated"),
    # 5. Mild / Descriptive (6)
    ("Mild Descriptive", "I waited forty minutes for a lukewarm cup of coffee"),
    ("Mild Descriptive", "The chairs were slightly stiff during the three hour seminar"),
    ("Mild Descriptive", "Portions are decent for the price and parking is convenient"),
    ("Mild Descriptive", "The jacket fits comfortably and keeps out light autumn rain"),
    ("Mild Descriptive", "My package arrived two days late with a dented cardboard box"),
    ("Mild Descriptive", "A quiet cafe with reliable wifi and plenty of power outlets"),
]


class FaithfulnessBenchmark:
    """Runs multi-method faithfulness evaluation across a curated review suite."""

    def __init__(self, pipeline: SentimentXAIPipeline = None) -> None:
        self.pipeline = pipeline or SentimentXAIPipeline(evaluate_faithfulness=True)

    def run(self, samples: List[Tuple[str, str]] = None) -> Dict[str, object]:
        dataset = samples if samples is not None else BENCHMARK_REVIEWS
        t0 = time.perf_counter()
        self.pipeline.ensure_ready()

        method_keys = [a.key for a in self.pipeline.attributors]
        method_names = {a.key: a.name for a in self.pipeline.attributors}
        comps: Dict[str, List[float]] = {k: [] for k in method_keys}
        suffs: Dict[str, List[float]] = {k: [] for k in method_keys}
        wins: Dict[str, int] = {k: 0 for k in method_keys}
        max_err_attn = 0.0
        max_err_ln = 0.0
        per_sample = []

        for category, text in dataset:
            res = self.pipeline.analyze(text)
            for l_idx in range(res.trace.n_layers):
                lm = res.trace.get_layer(l_idx).metrics
                max_err_attn = max(max_err_attn, lm.attn_weights_max_abs_diff)
                max_err_ln = max(max_err_ln, lm.residual_ln_max_abs_diff)

            row_comp = {}
            row_suff = {}
            for k in method_keys:
                attr = res.attributions[k]
                c_val = float(attr.comprehensiveness)
                s_val = float(attr.sufficiency)
                comps[k].append(c_val)
                suffs[k].append(s_val)
                row_comp[k] = round(c_val, 4)
                row_suff[k] = round(s_val, 4)

            best_comp = max(row_comp.values())
            for k in method_keys:
                if abs(row_comp[k] - best_comp) < 1e-6:
                    wins[k] += 1

            per_sample.append(
                {
                    "category": category,
                    "text": text,
                    "pred": res.trace.pred_label,
                    "confidence": round(res.trace.confidence, 4),
                    "comprehensiveness": row_comp,
                    "sufficiency": row_suff,
                }
            )

        elapsed = round(time.perf_counter() - t0, 2)
        summary = {}
        n = len(dataset)
        for k in method_keys:
            c_arr = np.asarray(comps[k], dtype=np.float64)
            s_arr = np.asarray(suffs[k], dtype=np.float64)
            summary[k] = {
                "name": method_names[k],
                "comp_mean": round(float(c_arr.mean()), 4),
                "comp_std": round(float(c_arr.std()), 4),
                "suff_mean": round(float(s_arr.mean()), 4),
                "suff_std": round(float(s_arr.std()), 4),
                "win_count": wins[k],
                "win_rate": round(wins[k] / n, 4) if n else 0.0,
            }

        return {
            "n_samples": n,
            "elapsed_seconds": elapsed,
            "max_attn_error_across_all": max_err_attn,
            "max_ln_error_across_all": max_err_ln,
            "summary": summary,
            "samples": per_sample,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 30-sentence XAI faithfulness benchmark.")
    ap.add_argument(
        "--save-json",
        default="output/faithfulness_benchmark_30.json",
        help="Path to write full JSON results.",
    )
    args = ap.parse_args()

    bench = FaithfulnessBenchmark()
    report = bench.run()

    os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
    with open(args.save_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"=== 30-Sentence Faithfulness Benchmark ({report['elapsed_seconds']}s) ===")
    print(
        f"Max recomputation error across all {report['n_samples']}x6 layers: "
        f"attn={report['max_attn_error_across_all']:.2e}, "
        f"ln={report['max_ln_error_across_all']:.2e}\n"
    )
    print(
        f"{'Method':<28s} {'Comp ↑ (Mean ± Std)':<24s} {'Suff ↓ (Mean ± Std)':<24s} {'Top-1 Wins'}"
    )
    print("-" * 88)
    for k, s in report["summary"].items():
        print(
            f"{s['name']:<26s} "
            f"{s['comp_mean']*100:6.2f}% ± {s['comp_std']*100:5.2f}%      "
            f"{s['suff_mean']*100:6.2f}% ± {s['suff_std']*100:5.2f}%      "
            f"{s['win_count']:2d}/{report['n_samples']} ({s['win_rate']*100:4.1f}%)"
        )
    print(f"\nSaved full JSON -> {args.save_json}")


if __name__ == "__main__":
    main()

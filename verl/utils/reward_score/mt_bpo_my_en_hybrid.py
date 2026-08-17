# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import urllib.error
import urllib.request

import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer
from sacrebleu.metrics import CHRF


BAD_TRANSLATION_PATTERNS = (
    "Sila terjemahkan teks sumber daripada Bahasa Inggeris ke Bahasa Melayu",
    "Please translate the source text from Malay to English",
)


def compare_tow_str(guess_str, chosen):
    length_guess = len(str(guess_str).split())
    length_reference = len(str(chosen).split())

    if length_reference == 0:
        return -1.5
    if length_reference * (1 - 0.15) <= length_guess <= length_reference * (1 + 0.15):
        return 2.0
    if length_reference * (1 - 0.3) <= length_guess <= length_reference * (1 + 0.3):
        return 0.5
    if length_reference * (1 - 0.5) <= length_guess <= length_reference * (1 + 0.5):
        return -1.0
    return -1.5


def no_need_str(guess_str, chosen=None):
    guess_str = str(guess_str or "")
    guess_lower = guess_str.lower()
    for pattern in BAD_TRANSLATION_PATTERNS:
        if pattern.lower() in guess_lower:
            return -3.0
    if len(guess_str.split()) >= 5 and guess_str.strip().endswith("Sila"):
        return -3.0
    return 0.0


def translation_reward(pred, answer, lang_type="English", temperature=1.0, return_details=False):
    pred = str(pred).strip() if pred else ""
    answer = str(answer).strip() if answer else ""

    if not pred or not answer:
        empty = {"combined": 0.0, "bleu": 0.0, "chrf": 0.0, "rouge": 0.0}
        return empty if return_details else 0.0

    base_weights = {
        "bleu": 0.15,
        "chrf": 0.30,
        "rouge": 0.15,
    }
    scores = {}
    used_weights = {}

    try:
        ref_tokens = [answer.split()]
        cand_tokens = pred.split()
        smooth_fn = SmoothingFunction().method4
        bleu = sentence_bleu(
            ref_tokens,
            cand_tokens,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smooth_fn,
        )
        scores["bleu"] = float(bleu)
        used_weights["bleu"] = base_weights["bleu"]
    except Exception as exc:
        print(f"BLEU compute failed: {exc}")

    try:
        chrf_metric = CHRF(word_order=2)
        chrf_score = chrf_metric.sentence_score(pred, [answer])
        scores["chrf"] = float(chrf_score.score / 100.0)
        used_weights["chrf"] = base_weights["chrf"]
    except Exception as exc:
        print(f"chrF++ compute failed: {exc}")

    try:
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rouge_scores = scorer.score(answer, pred)
        scores["rouge"] = float(rouge_scores["rougeL"].fmeasure)
        used_weights["rouge"] = base_weights["rouge"]
    except Exception as exc:
        print(f"ROUGE compute failed: {exc}")

    if not scores:
        return {"combined": 0.0} if return_details else 0.0

    total_weight = sum(used_weights.values())
    if total_weight <= 0:
        return {"combined": 0.0} if return_details else 0.0

    normalized_weights = {k: v / total_weight for k, v in used_weights.items()}
    combined = sum(scores[metric] * normalized_weights[metric] for metric in scores)

    if temperature != 1.0:
        p = np.clip(combined, 1e-7, 1 - 1e-7)
        logit = np.log(p / (1 - p))
        combined = 1 / (1 + np.exp(-(logit / temperature)))

    if return_details:
        scores["combined"] = float(combined)
        return scores
    return float(combined)


def _first_non_empty(mapping, keys, default=None):
    for key in keys:
        value = mapping.get(key)
        if value is not None and str(value).strip():
            return value
    return default


def _extract_score_model_fields(extra_info):
    src_lang = _first_non_empty(extra_info, ("src_lang",))
    tgt_lang = _first_non_empty(extra_info, ("tgt_lang",))
    src_text = _first_non_empty(
        extra_info,
        ("src_text", "source_text", "source", "raw_source", "input", "query"),
        "",
    )

    missing_fields = []
    if src_lang is None:
        missing_fields.append("extra_info['src_lang']")
    if tgt_lang is None:
        missing_fields.append("extra_info['tgt_lang']")
    if missing_fields:
        raise ValueError(f"Score model language fields missing: {', '.join(missing_fields)}")

    return str(src_lang), str(tgt_lang), str(src_text)


def _parse_rm_score(response):
    if isinstance(response, (int, float)):
        return float(response)
    if isinstance(response, list) and response:
        return _parse_rm_score(response[0])
    if not isinstance(response, dict):
        raise ValueError(f"Unsupported reward model response type: {type(response)}")

    for key in ("score", "rm_score", "score_3_4", "prob_3_4", "probability"):
        if key in response:
            return float(response[key])

    data = response.get("data")
    if data is not None:
        return _parse_rm_score(data)

    raise ValueError(f"Cannot find reward score in response: {response}")


def _call_reward_model(
    rm_url,
    src_lang,
    tgt_lang,
    src_text,
    tgt_text,
    ground_truth,
    data_source,
    timeout,
):
    payload = {
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "src_text": src_text,
        "tgt_text": tgt_text,
        "ground_truth": ground_truth,
        "data_source": data_source,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        rm_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=float(timeout)) as response:
        response_body = response.read().decode("utf-8")
    return _parse_rm_score(json.loads(response_body))


def _scale_rm_score(rm_score, rm_score_scale):
    if rm_score_scale == "minus_one_to_one":
        return 2.0 * float(rm_score) - 1.0
    if rm_score_scale == "zero_to_one":
        return float(rm_score)
    if rm_score_scale == "raw":
        return float(rm_score)
    raise ValueError(f"Unsupported rm_score_scale: {rm_score_scale}")


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info,
    method="strict",
    format_score=0.0,
    score=1.0,
    rm_url="",
    rule_weight=0.7,
    rm_weight=0.3,
    length_weight=0.3,
    metric_weight=0.7,
    rm_score_scale="minus_one_to_one",
    rm_timeout=10.0,
    rm_fail_closed=False,
    rm_on_error_score=None,
):
    extra_info = dict(extra_info or {})
    solution_str = str(solution_str or "")
    ground_truth = str(ground_truth or "")

    source_lang_type = extra_info.get(
        "source_lang_type",
        extra_info.get("lang_type", extra_info.get("src_lang", "English")),
    )

    length_score = compare_tow_str(solution_str, ground_truth)
    metric_details = translation_reward(solution_str, ground_truth, source_lang_type, return_details=True)
    metric_score = float(metric_details.get("combined", 0.0))
    bad_penalty = no_need_str(solution_str, ground_truth)
    if bad_penalty != 0:
        print(f"\n\n\n*********hybrid reward caught bad pattern: {bad_penalty}*********\n\n\n")

    rule_quality_score = float(length_weight) * length_score + float(metric_weight) * metric_score
    rule_score = rule_quality_score + bad_penalty

    rm_score = None
    rm_score_scaled = None
    rm_error = ""
    if rm_url:
        try:
            src_lang, tgt_lang, src_text = _extract_score_model_fields(extra_info)
            rm_score = _call_reward_model(
                rm_url=rm_url,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                src_text=src_text,
                tgt_text=solution_str,
                ground_truth=ground_truth,
                data_source=data_source,
                timeout=rm_timeout,
            )
            rm_score_scaled = _scale_rm_score(rm_score, rm_score_scale)
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError) as exc:
            rm_error = str(exc)
            if rm_fail_closed:
                raise
            if rm_on_error_score is not None:
                rm_score = float(rm_on_error_score)
                rm_score_scaled = _scale_rm_score(rm_score, rm_score_scale)
            else:
                print(f"Reward model call failed, fallback to rule-only reward: {exc}")

    effective_rule_weight = float(rule_weight)

    if rm_score_scaled is None:
        if rm_url:
            print(
                "\n"
                + "=" * 96
                + "\n"
                + "[HYBRID REWARD WARNING] rm_score_scaled is None; fallback to rule-only reward.\n"
                + f"data_source={data_source}\n"
                + f"rm_url={rm_url}\n"
                + f"rm_error={rm_error or 'reward model did not return an available score'}\n"
                + f"rule_weight={rule_weight}, rm_weight={rm_weight}, rule_quality_score={rule_quality_score}\n"
                + "=" * 96
                + "\n"
            )
        hybrid_quality_score = rule_quality_score
    else:
        effective_rm_weight = float(rm_weight)
        quality_weight_sum = effective_rule_weight + effective_rm_weight
        if quality_weight_sum <= 0:
            hybrid_quality_score = rule_quality_score
        else:
            hybrid_quality_score = (
                effective_rule_weight * rule_quality_score + effective_rm_weight * float(rm_score_scaled)
            ) / quality_weight_sum

    final_score = float(hybrid_quality_score + bad_penalty)

    return {
        "score": final_score,
        "rule_score": float(rule_score),
        "rule_quality_score": float(rule_quality_score),
        "length_score": float(length_score),
        "metric_score": float(metric_score),
        "bad_penalty": float(bad_penalty),
        "rm_score": float(rm_score) if rm_score is not None else -1.0,
        "rm_score_scaled": float(rm_score_scaled) if rm_score_scaled is not None else 0.0,
        "rm_available": 1.0 if rm_score_scaled is not None else 0.0,
        "rm_error": rm_error,
    }

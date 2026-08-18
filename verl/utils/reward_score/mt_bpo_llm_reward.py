"""LLM-as-a-judge reward for MT outputs.

The preferred entry point for GRPO is ``compute_llm_reward_batch``: one source
text plus a group of candidate translations, returning one normalized 0..1
score per candidate. ``compute_llm_reward`` is kept for standalone single
candidate tests.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed


DEFAULT_COMPASS_API_KEY = ""
DEFAULT_COMPASS_BASE_URL = "https://compass.llm.shopee.io/compass-api/v1"
DEFAULT_COMPASS_MODEL = "compass-max"

DEFAULT_LLM_TIMEOUT = 30.0
DEFAULT_LLM_MAX_RETRIES = 2
DEFAULT_LLM_RETRY_SLEEP = 1.0
DEFAULT_LLM_RETRY_BACKOFF = 2.0
DEFAULT_LLM_MAX_TOKENS = 2048
DEFAULT_LLM_TEMPERATURE = 0.0
DEFAULT_LLM_RATE_LIMIT_PER_MINUTE = 900
DEFAULT_LLM_MAX_WORKERS = 64
DEFAULT_LLM_SMOOTH_RATE_LIMIT = True
DEFAULT_LLM_CACHE_SIZE = 8192
DEFAULT_LLM_MIN_SCORE = 1.0
DEFAULT_LLM_MAX_SCORE = 5.0
DEFAULT_TYPE_REWARD_BONUS = 3.0
DEFAULT_TYPE_LABELS = ("餐饮", "其他")
DEFAULT_RAG_LLM_DIMENSIONS = (
    "example_pattern_adherence",
    "terminology_consistency",
    "no_over_copying",
    "sentence_function_preservation",
    "example_grounded_adequacy",
    "example_aware_pairwise_preference",
)
DEFAULT_RAG_LLM_WEIGHTS = {
    "example_pattern_adherence": 1.0,
    "terminology_consistency": 1.0,
    "no_over_copying": 1.0,
    "sentence_function_preservation": 1.0,
    "example_grounded_adequacy": 1.0,
    "example_aware_pairwise_preference": 1.0,
}

_RATE_LIMIT_LOCK = threading.Lock()
_REQUEST_TIMESTAMPS = deque()
_NEXT_REQUEST_TIME = 0.0
_CACHE_LOCK = threading.Lock()
_CACHE = OrderedDict()


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _normalize_text(value):
    return str(value or "").strip()


def _normalize_type_labels(type_labels):
    if type_labels is None:
        return DEFAULT_TYPE_LABELS
    if isinstance(type_labels, str):
        text = _normalize_text(type_labels)
        if not text:
            return DEFAULT_TYPE_LABELS
        try:
            parsed = json.loads(text)
            if isinstance(parsed, (list, tuple)):
                labels = [_normalize_text(label) for label in parsed]
            else:
                labels = [_normalize_text(parsed)]
        except Exception:
            labels = [_normalize_text(label) for label in re.split(r"[,，]", text)]
        labels = [label for label in labels if label]
        return tuple(labels) if labels else DEFAULT_TYPE_LABELS
    labels = [_normalize_text(label) for label in type_labels if _normalize_text(label)]
    return tuple(labels) if labels else DEFAULT_TYPE_LABELS


def _normalize_compare_text(value):
    return " ".join(str(value or "").strip().lower().split())


def _same_nonempty_text(left, right):
    left_norm = _normalize_compare_text(left)
    right_norm = _normalize_compare_text(right)
    return bool(left_norm) and left_norm == right_norm


def _truncate_text(value, max_chars=500):
    text = _normalize_text(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...(truncated)"


def _coerce_examples(examples, max_examples=8, max_chars_per_field=500):
    """Normalize retrieved MT examples from extra_info into compact dicts."""
    if examples is None:
        return []
    if isinstance(examples, str):
        text = _normalize_text(examples)
        if not text:
            return []
        try:
            examples = json.loads(text)
        except Exception:
            return [{"source": _truncate_text(text, max_chars_per_field), "translation": ""}]
    if isinstance(examples, dict):
        if "examples" in examples:
            return _coerce_examples(examples.get("examples"), max_examples=max_examples, max_chars_per_field=max_chars_per_field)
        examples = [examples]
    if not isinstance(examples, (list, tuple)):
        return [{"source": _truncate_text(examples, max_chars_per_field), "translation": ""}]

    normalized = []
    for item in examples:
        if len(normalized) >= int(max_examples):
            break
        if isinstance(item, dict):
            source = (
                item.get("source")
                or item.get("src")
                or item.get("src_text")
                or item.get("source_text")
                or item.get("input")
                or item.get("query")
                or ""
            )
            translation = (
                item.get("translation")
                or item.get("tgt")
                or item.get("tgt_text")
                or item.get("target")
                or item.get("target_text")
                or item.get("output")
                or item.get("value")
                or ""
            )
            if not translation and len(item) == 1:
                key, value = next(iter(item.items()))
                source = source or key
                translation = value
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            source, translation = item[0], item[1]
        else:
            source, translation = item, ""
        source = _truncate_text(source, max_chars_per_field)
        translation = _truncate_text(translation, max_chars_per_field)
        if source or translation:
            normalized.append({"source": source, "translation": translation})
    return normalized


def _format_examples_block(examples, max_examples=8):
    normalized = _coerce_examples(examples, max_examples=max_examples)
    if not normalized:
        return "No retrieved examples are available."
    lines = []
    for idx, item in enumerate(normalized, start=1):
        lines.append(f"Example {idx}:")
        lines.append(f"Source: {item.get('source', '')}")
        lines.append(f"Translation: {item.get('translation', '')}")
    return "\n".join(lines)


def _get_extra(extra_info, key, default=""):
    if not isinstance(extra_info, dict):
        return default
    value = extra_info.get(key, default)
    if value is None:
        return default
    return value


def _extract_fields(solution_str, ground_truth, extra_info):
    src_text = _normalize_text(_get_extra(extra_info, "src_text", ""))
    src_lang = _normalize_text(
        _get_extra(extra_info, "src_lang", "")
        or _get_extra(extra_info, "source_lang_type", "")
        or _get_extra(extra_info, "lang_type", "")
    )
    tgt_lang = _normalize_text(_get_extra(extra_info, "tgt_lang", ""))
    reference_text = _normalize_text(ground_truth or _get_extra(extra_info, "chosen", ""))
    target_text = _normalize_text(solution_str)
    return src_text, src_lang, tgt_lang, reference_text, target_text


def _clip01(value):
    value = _safe_float(value, 0.0)
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _normalize_raw_score(raw_score):
    raw_score = _safe_float(raw_score, DEFAULT_LLM_MIN_SCORE)
    if raw_score < DEFAULT_LLM_MIN_SCORE:
        raw_score = DEFAULT_LLM_MIN_SCORE
    if raw_score > DEFAULT_LLM_MAX_SCORE:
        raw_score = DEFAULT_LLM_MAX_SCORE
    return (raw_score - DEFAULT_LLM_MIN_SCORE) / (DEFAULT_LLM_MAX_SCORE - DEFAULT_LLM_MIN_SCORE)


def _cache_get(key):
    with _CACHE_LOCK:
        value = _CACHE.get(key)
        if value is None:
            return None
        _CACHE.move_to_end(key)
        return dict(value)


def _cache_set(key, value, cache_size):
    cache_size = max(0, int(cache_size))
    if cache_size <= 0:
        return
    with _CACHE_LOCK:
        _CACHE[key] = dict(value)
        _CACHE.move_to_end(key)
        while len(_CACHE) > cache_size:
            _CACHE.popitem(last=False)


def _acquire_rate_slot(rate_limit_per_minute):
    global _NEXT_REQUEST_TIME
    rate_limit_per_minute = max(1, int(rate_limit_per_minute))
    while True:
        with _RATE_LIMIT_LOCK:
            now = time.monotonic()
            if DEFAULT_LLM_SMOOTH_RATE_LIMIT:
                min_interval = 60.0 / float(rate_limit_per_minute)
                reserved_time = max(now, _NEXT_REQUEST_TIME)
                _NEXT_REQUEST_TIME = reserved_time + min_interval
            else:
                reserved_time = now

            cutoff = now - 60.0
            while _REQUEST_TIMESTAMPS and _REQUEST_TIMESTAMPS[0] < cutoff:
                _REQUEST_TIMESTAMPS.popleft()
            if len(_REQUEST_TIMESTAMPS) < rate_limit_per_minute:
                _REQUEST_TIMESTAMPS.append(reserved_time)
                sleep_seconds = max(0.0, reserved_time - now)
                break

            rolling_sleep = max(0.05, 60.0 - (now - _REQUEST_TIMESTAMPS[0]))
            _NEXT_REQUEST_TIME = max(_NEXT_REQUEST_TIME, now + rolling_sleep)
            sleep_seconds = min(rolling_sleep, 1.0)
        time.sleep(sleep_seconds)

    if sleep_seconds > 0:
        time.sleep(sleep_seconds)


def _build_messages(src_text, src_lang, tgt_lang, reference_text, target_text):
    source_lang_desc = src_lang or "the language of the source text"
    reference_block = (
        f"\nReference translation, if available:\n```{reference_text}```\n"
        if reference_text
        else "\nReference translation: unavailable\n"
    )
    user_content = (
        "Evaluate the translation quality for a machine translation task.\n"
        f"Source language: {source_lang_desc}\n"
        f"Target language: {tgt_lang or 'unknown'}\n"
        f"Source text:\n```{src_text}```\n"
        f"Candidate translation:\n```{target_text}```\n"
        f"{reference_block}\n"
        "Hard rules, apply before the scoring rubric:\n"
        "- If the candidate translation is mainly not written in the target language, set overall_score to 1.\n"
        "- If the candidate copies the source text when source and target languages are different, set overall_score to 1.\n"
        "- If the candidate is empty, mostly untranslated, or hallucinated unrelated content, set overall_score to 1.\n"
        "- Do not give a high score only because the candidate is fluent in the wrong language.\n\n"
        "Scoring rubric after hard rules:\n"
        "5 = outstanding translation: fully preserves the original meaning, sounds less mechanical, "
        "more like natural human speech, and reads more smoothly.\n"
        "4 = excellent translation: accurate meaning, fluent, correct target language, no important omissions/additions.\n"
        "3 = usable translation: mostly correct, minor fluency or wording issues.\n"
        "2 = flawed translation: understandable but has important semantic, omission/addition, fluency, or terminology errors.\n"
        "1 = bad translation: wrong target language, untranslated, empty, hallucinated, or meaning is mostly wrong.\n\n"
        "Return JSON only, no markdown. Required schema:\n"
        "{\"overall_score\": 1|2|3|4|5, \"target_language_correct\": true|false, \"reason\": \"short reason\"}"
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a strict but fair multilingual translation evaluator. "
                "You only output valid JSON."
            ),
        },
        {"role": "user", "content": user_content},
    ]


def _build_batch_messages(src_text, src_lang, tgt_lang, reference_text, rejected_text, candidate_texts):
    source_lang_desc = src_lang or "the language of the source text"
    example_blocks = []
    if reference_text:
        example_blocks.append(
            "Positive example / correct reference translation:\n"
            f"```{reference_text}```\n"
            "Use this as a high-quality reference for adequacy, terminology, and target-language style."
        )
    if rejected_text:
        example_blocks.append(
            "Negative example / known bad translation:\n"
            f"```{rejected_text}```\n"
            "Use this as a low-quality contrastive example. Similar candidates should receive a low score."
        )
    examples_block = "\n\n".join(example_blocks)
    if examples_block:
        examples_block = "\nExamples for this source text:\n" + examples_block + "\n"
    else:
        examples_block = "\nNo positive or negative examples are available for this source text.\n"
    candidates = [
        {
            "index": idx,
            "candidate_translation": _normalize_text(candidate),
        }
        for idx, candidate in enumerate(candidate_texts)
    ]
    user_content = (
        "Evaluate multiple candidate translations for the same machine translation task.\n"
        f"Source language: {source_lang_desc}\n"
        f"Target language: {tgt_lang or 'unknown'}\n"
        f"Source text:\n```{src_text}```\n"
        f"{examples_block}\n"
        "Candidate translations are provided as JSON:\n"
        f"{json.dumps(candidates, ensure_ascii=False, indent=2)}\n\n"
        "Hard rules, apply independently to each candidate before the scoring rubric:\n"
        "- If a candidate is mainly not written in the target language, set overall_score to 1.\n"
        "- If a candidate copies the source text when source and target languages are different, set overall_score to 1.\n"
        "- If a candidate is empty, mostly untranslated, or hallucinated unrelated content, set overall_score to 1.\n"
        "- Do not give a high score only because the candidate is fluent in the wrong language.\n\n"
        "Scoring rubric after hard rules:\n"
        "5 = outstanding translation: fully preserves the original meaning, sounds less mechanical, "
        "more like natural human speech, and reads more smoothly.\n"
        "4 = excellent translation: accurate meaning, fluent, correct target language, no important omissions/additions.\n"
        "3 = usable translation: mostly correct, minor fluency or wording issues.\n"
        "2 = flawed translation: understandable but has important semantic, omission/addition, fluency, or terminology errors.\n"
        "1 = bad translation: wrong target language, untranslated, empty, hallucinated, or meaning is mostly wrong.\n\n"
        "Return JSON only, no markdown. Required schema:\n"
        "{\"scores\": [{\"index\": 0, \"overall_score\": 1|2|3|4|5, "
        "\"target_language_correct\": true|false, \"reason\": \"short reason\"}]}\n"
        "The scores array must contain exactly one item for every candidate index."
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a strict but fair multilingual translation evaluator. "
                "You only output valid JSON."
            ),
        },
        {"role": "user", "content": user_content},
    ]


def _build_type_batch_messages(src_text, src_lang, tgt_lang, candidate_texts, type_labels=DEFAULT_TYPE_LABELS):
    source_lang_desc = src_lang or "the language of the source text"
    normalized_labels = list(_normalize_type_labels(type_labels))
    if not normalized_labels:
        normalized_labels = list(DEFAULT_TYPE_LABELS)
    candidates = [
        {
            "index": idx,
            "candidate_translation": _normalize_text(candidate),
        }
        for idx, candidate in enumerate(candidate_texts)
    ]
    label_json = json.dumps(normalized_labels, ensure_ascii=False)
    user_content = (
        "Classify the business scenario of each candidate translation. "
        "This is a scene/category classification task, not a translation quality scoring task.\n"
        f"Allowed labels, choose exactly one: {label_json}\n"
        "Definitions:\n"
        "- 餐饮: food delivery, restaurant, menu, dish name, beverage, meal set, topping, dining, order, "
        "food promotion, or merchant text related to food and drinks.\n"
        "- 其他: any content not related to food, restaurants, dishes, beverages, dining, or food ordering.\n\n"
        f"Source language: {source_lang_desc}\n"
        f"Target language: {tgt_lang or 'unknown'}\n"
        f"Source text:\n```{src_text}```\n"
        "Candidate translations are provided as JSON:\n"
        f"{json.dumps(candidates, ensure_ascii=False, indent=2)}\n\n"
        "Rules:\n"
        "- Decide the scenario from the source text and candidate translation together.\n"
        "- Short menu words, dish names, toppings, drinks, combo names, and restaurant item names are 餐饮.\n"
        "- If the candidate is malformed but the source is clearly food/restaurant/menu content, choose 餐饮.\n"
        "- If neither the source nor candidate indicates food/restaurant/menu/dining content, choose 其他.\n"
        "- Return JSON only, no markdown, no extra text.\n\n"
        "Required schema:\n"
        "{\"results\": [{\"index\": 0, \"type\": \"餐饮\"|\"其他\", \"reason\": \"short reason\"}]}\n"
        "The results array must contain exactly one item for every candidate index."
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a strict scenario classifier for ecommerce machine translation data. "
                "You only output valid JSON."
            ),
        },
        {"role": "user", "content": user_content},
    ]


def _extract_json_object(text):
    text = _normalize_text(text)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def parse_llm_score(answer_text):
    text = _normalize_text(answer_text)
    try:
        data = json.loads(_extract_json_object(text))
        for key in ("overall_score", "score", "translation_score"):
            if key in data:
                score = int(float(data[key]))
                if 1 <= score <= 5:
                    return score
    except Exception:
        pass

    patterns = [
        r'"?(?:overall_score|score|translation_score)"?\s*[:=]\s*([1-5])\b',
        r"\boverall\s+score\s*(?:is|:|=)?\s*([1-5])\b",
        r"\bscore\s*(?:is|:|=)?\s*([1-5])\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def parse_llm_scores(answer_text, expected_len):
    expected_len = int(expected_len)
    if expected_len <= 0:
        return []
    text = _normalize_text(answer_text)
    scores = [None] * expected_len
    try:
        data = json.loads(_extract_json_object(text))
        raw_scores = data.get("scores", data)
        if isinstance(raw_scores, list):
            if all(not isinstance(item, dict) for item in raw_scores):
                for idx, value in enumerate(raw_scores[:expected_len]):
                    score = int(float(value))
                    if 1 <= score <= 5:
                        scores[idx] = score
            else:
                for fallback_idx, item in enumerate(raw_scores):
                    if not isinstance(item, dict):
                        continue
                    idx = item.get("index", fallback_idx)
                    try:
                        idx = int(idx)
                    except (TypeError, ValueError):
                        continue
                    if idx < 0 or idx >= expected_len:
                        continue
                    value = item.get("overall_score", item.get("score", item.get("translation_score")))
                    try:
                        score = int(float(value))
                    except (TypeError, ValueError):
                        continue
                    if 1 <= score <= 5:
                        if item.get("target_language_correct") is False:
                            score = min(score, 1)
                        scores[idx] = score
        if all(score is not None for score in scores):
            return scores
    except Exception:
        pass

    for idx, score_text in re.findall(
        r'"?index"?\s*[:=]\s*(\d+).*?"?(?:overall_score|score|translation_score)"?\s*[:=]\s*([1-5])\b',
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        idx = int(idx)
        if 0 <= idx < expected_len:
            scores[idx] = int(score_text)
    return scores


_TYPE_ALIAS_TO_LABEL = {
    "餐饮": "餐饮",
    "餐飲": "餐饮",
    "美食": "餐饮",
    "食品": "餐饮",
    "食物": "餐饮",
    "外卖": "餐饮",
    "外賣": "餐饮",
    "餐厅": "餐饮",
    "餐廳": "餐饮",
    "饭店": "餐饮",
    "飯店": "餐饮",
    "饮品": "餐饮",
    "飲品": "餐饮",
    "菜品": "餐饮",
    "菜单": "餐饮",
    "菜單": "餐饮",
    "food": "餐饮",
    "foods": "餐饮",
    "restaurant": "餐饮",
    "restaurants": "餐饮",
    "dining": "餐饮",
    "meal": "餐饮",
    "meals": "餐饮",
    "menu": "餐饮",
    "dish": "餐饮",
    "dishes": "餐饮",
    "beverage": "餐饮",
    "beverages": "餐饮",
    "drink": "餐饮",
    "drinks": "餐饮",
    "fooddelivery": "餐饮",
    "foodandbeverage": "餐饮",
    "f&b": "餐饮",
    "fnb": "餐饮",
    "其他": "其他",
    "其它": "其他",
    "别的": "其他",
    "別的": "其他",
    "非餐饮": "其他",
    "非餐飲": "其他",
    "非食品": "其他",
    "other": "其他",
    "others": "其他",
    "general": "其他",
    "misc": "其他",
    "miscellaneous": "其他",
    "nonfood": "其他",
    "non-food": "其他",
    "notfood": "其他",
    "not-food": "其他",
    "nonrestaurant": "其他",
    "non-restaurant": "其他",
}


def normalize_type_label(value):
    text = _normalize_text(value)
    if not text:
        return ""
    compact = re.sub(r"[\s_]+", "", text.strip().lower())
    compact = compact.strip("\"'`.,;:，。；：[]{}()（）")
    if compact in _TYPE_ALIAS_TO_LABEL:
        return _TYPE_ALIAS_TO_LABEL[compact]
    if "非餐饮" in compact or "非餐飲" in compact or "非食品" in compact:
        return "其他"
    if "餐饮" in compact or "餐飲" in compact or "美食" in compact or "外卖" in compact:
        return "餐饮"
    if compact in {"0", "a"}:
        return "餐饮"
    if compact in {"1", "b"}:
        return "其他"
    return ""


def parse_type_label(answer_text):
    text = _normalize_text(answer_text)
    if not text:
        return ""
    try:
        data = json.loads(_extract_json_object(text))
        if isinstance(data, dict):
            for key in ("type", "label", "category", "scene", "scenario", "result"):
                label = normalize_type_label(data.get(key))
                if label:
                    return label
            results = data.get("results")
            if isinstance(results, list) and results:
                first = results[0]
                if isinstance(first, dict):
                    for key in ("type", "label", "category", "scene", "scenario", "result"):
                        label = normalize_type_label(first.get(key))
                        if label:
                            return label
        elif isinstance(data, list) and data:
            first = data[0]
            if isinstance(first, dict):
                for key in ("type", "label", "category", "scene", "scenario", "result"):
                    label = normalize_type_label(first.get(key))
                    if label:
                        return label
            else:
                label = normalize_type_label(first)
                if label:
                    return label
    except Exception:
        pass

    labels = set()
    for raw in re.findall(r"(餐饮|餐飲|其他|其它|非餐饮|非餐飲|food|restaurant|dining|menu|other|non[- ]?food)", text, re.I):
        label = normalize_type_label(raw)
        if label:
            labels.add(label)
    if len(labels) == 1:
        return next(iter(labels))
    return ""


def parse_type_labels(answer_text, expected_len):
    expected_len = int(expected_len)
    if expected_len <= 0:
        return []
    text = _normalize_text(answer_text)
    labels = [""] * expected_len
    try:
        data = json.loads(_extract_json_object(text))
        raw_results = data.get("results", data) if isinstance(data, dict) else data
        if isinstance(raw_results, list):
            if all(not isinstance(item, dict) for item in raw_results):
                for idx, value in enumerate(raw_results[:expected_len]):
                    labels[idx] = normalize_type_label(value)
            else:
                for fallback_idx, item in enumerate(raw_results):
                    if not isinstance(item, dict):
                        continue
                    idx = item.get("index", fallback_idx)
                    try:
                        idx = int(idx)
                    except (TypeError, ValueError):
                        continue
                    if idx < 0 or idx >= expected_len:
                        continue
                    for key in ("type", "label", "category", "scene", "scenario", "result"):
                        label = normalize_type_label(item.get(key))
                        if label:
                            labels[idx] = label
                            break
        if all(labels):
            return labels
    except Exception:
        pass

    for idx, raw_label in re.findall(
        r'"?index"?\s*[:=]\s*(\d+).*?"?(?:type|label|category|scene|scenario|result)"?\s*[:=]\s*"?([^",}\]\n]+)',
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        idx = int(idx)
        if 0 <= idx < expected_len:
            labels[idx] = normalize_type_label(raw_label)
    return labels


def _parse_target_language_correct(answer_text):
    text = _normalize_text(answer_text)
    try:
        data = json.loads(_extract_json_object(text))
        value = data.get("target_language_correct")
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "yes", "1"}:
                return True
            if normalized in {"false", "no", "0"}:
                return False
    except Exception:
        return None
    return None


def _parse_openai_compatible_response(response):
    if not isinstance(response, dict):
        raise ValueError(f"Unsupported response type: {type(response)}")
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"Cannot find choices in response: {response}")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    if isinstance(message, dict):
        content = message.get("content")
        if content:
            return str(content), str(choice.get("finish_reason") or "")
    text = choice.get("text") if isinstance(choice, dict) else None
    if text:
        return str(text), str(choice.get("finish_reason") or "")
    raise ValueError(f"Cannot find answer text in response: {response}")


def _call_compass_once(
    messages,
    api_key,
    base_url,
    model,
    timeout,
    max_tokens,
    temperature,
    rate_limit_per_minute,
):
    _acquire_rate_slot(rate_limit_per_minute)
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": int(max_tokens),
        "temperature": float(temperature),
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "verl-llm-reward/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=float(timeout)) as response:
        response_body = response.read().decode("utf-8")
    return _parse_openai_compatible_response(json.loads(response_body))


def _call_compass_with_retries(
    messages,
    api_key,
    base_url,
    model,
    timeout,
    max_tokens,
    temperature,
    max_retries,
    retry_sleep,
    retry_backoff,
    rate_limit_per_minute,
):
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            answer_text, finish_reason = _call_compass_once(
                messages=messages,
                api_key=api_key,
                base_url=base_url,
                model=model,
                timeout=timeout,
                max_tokens=max_tokens,
                temperature=temperature,
                rate_limit_per_minute=rate_limit_per_minute,
            )
            raw_score = parse_llm_score(answer_text)
            if raw_score is not None:
                target_language_correct = _parse_target_language_correct(answer_text)
                if target_language_correct is False:
                    raw_score = min(raw_score, 1)
                return raw_score, answer_text, finish_reason, ""
            last_error = f"Cannot parse score from answer: {_truncate_text(answer_text, 300)}"
        except Exception as exc:
            last_error = str(exc)

        if attempt < max_retries:
            sleep_seconds = retry_sleep * (retry_backoff ** attempt)
            time.sleep(max(0.0, sleep_seconds))

    return None, "", "", last_error


def _call_compass_batch_with_retries(
    messages,
    api_key,
    base_url,
    model,
    expected_len,
    timeout,
    max_tokens,
    temperature,
    max_retries,
    retry_sleep,
    retry_backoff,
    rate_limit_per_minute,
):
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            answer_text, finish_reason = _call_compass_once(
                messages=messages,
                api_key=api_key,
                base_url=base_url,
                model=model,
                timeout=timeout,
                max_tokens=max_tokens,
                temperature=temperature,
                rate_limit_per_minute=rate_limit_per_minute,
            )
            raw_scores = parse_llm_scores(answer_text, expected_len)
            if len(raw_scores) == expected_len and all(score is not None for score in raw_scores):
                return raw_scores, answer_text, finish_reason, ""
            last_error = f"Cannot parse {expected_len} scores from answer: {_truncate_text(answer_text, 500)}"
        except Exception as exc:
            last_error = str(exc)

        if attempt < max_retries:
            sleep_seconds = retry_sleep * (retry_backoff ** attempt)
            time.sleep(max(0.0, sleep_seconds))

    return None, "", "", last_error


def _call_compass_type_batch_with_retries(
    messages,
    api_key,
    base_url,
    model,
    expected_len,
    timeout,
    max_tokens,
    temperature,
    max_retries,
    retry_sleep,
    retry_backoff,
    rate_limit_per_minute,
):
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            answer_text, finish_reason = _call_compass_once(
                messages=messages,
                api_key=api_key,
                base_url=base_url,
                model=model,
                timeout=timeout,
                max_tokens=max_tokens,
                temperature=temperature,
                rate_limit_per_minute=rate_limit_per_minute,
            )
            labels = parse_type_labels(answer_text, expected_len)
            if len(labels) == expected_len and all(labels):
                return labels, answer_text, finish_reason, ""
            last_error = f"Cannot parse {expected_len} type labels from answer: {_truncate_text(answer_text, 500)}"
        except Exception as exc:
            last_error = str(exc)

        if attempt < max_retries:
            sleep_seconds = retry_sleep * (retry_backoff ** attempt)
            time.sleep(max(0.0, sleep_seconds))

    return None, "", "", last_error


_RAG_LLM_DIMENSION_PROMPTS = {
    "example_pattern_adherence": (
        "Evaluate whether each candidate translation follows the reusable translation patterns from the retrieved examples. "
        "Focus on shared spans, phrase-level translation habits, sentence structure, and expression style that appear both in the source text and examples. "
        "High score means the candidate appropriately inherits these example patterns while still translating the current source."
    ),
    "terminology_consistency": (
        "Evaluate whether each candidate uses terminology consistently with the retrieved examples. "
        "If the examples show how domain terms, entities, product/service words, or recurring source expressions are translated, candidates should reuse the same terminology when the current source contains the same or equivalent terms. "
        "Do not penalize a candidate for not using an example term when the current source does not contain the corresponding meaning."
    ),
    "no_over_copying": (
        "Evaluate whether each candidate avoids over-copying the retrieved example translations. "
        "High score means it borrows useful patterns but does not copy an example translation verbatim or near-verbatim when that would omit or distort information from the current source. "
        "Low score means it mostly copies an example translation, ignores current-source-specific content, or is templated in a harmful way."
    ),
    "sentence_function_preservation": (
        "Evaluate whether each candidate preserves the sentence function of the current source while aligning with the examples. "
        "Check whether a question remains a question, a request remains a request, a complaint remains a complaint, an instruction remains an instruction, and the tone/politeness are appropriate for the target language. "
        "High score means the pragmatic function is preserved clearly."
    ),
    "example_grounded_adequacy": (
        "Evaluate adequacy of each candidate with the current source, using the retrieved examples only as translation guidance. "
        "High score means all important source meaning is covered, no important information is omitted, no unsupported detail is hallucinated, and example guidance is used only when relevant."
    ),
    "example_aware_pairwise_preference": (
        "Compare all candidate translations against each other for this source and retrieved examples. "
        "Assign higher scores to candidates that best use the examples, preserve source meaning, avoid harmful copying, and read naturally in the target language. "
        "This is a group-relative preference score: the best candidates in this list should receive higher scores than weaker candidates."
    ),
}


def _normalize_rag_dimensions(dimensions):
    if dimensions is None:
        return DEFAULT_RAG_LLM_DIMENSIONS
    if isinstance(dimensions, str):
        text = _normalize_text(dimensions)
        if not text:
            return DEFAULT_RAG_LLM_DIMENSIONS
        try:
            parsed = json.loads(text)
            if isinstance(parsed, (list, tuple)):
                items = parsed
            else:
                items = re.split(r"[,，]", text)
        except Exception:
            items = re.split(r"[,，]", text)
    else:
        items = dimensions
    dims = []
    for item in items:
        dim = _normalize_text(item)
        if dim in _RAG_LLM_DIMENSION_PROMPTS and dim not in dims:
            dims.append(dim)
    return tuple(dims) if dims else DEFAULT_RAG_LLM_DIMENSIONS


def _normalize_rag_weights(weights, dimensions):
    if weights is None:
        raw = {}
    elif isinstance(weights, str):
        text = _normalize_text(weights)
        try:
            raw = json.loads(text) if text else {}
        except Exception:
            raw = {}
            for pair in re.split(r"[,，]", text):
                if ":" in pair:
                    key, value = pair.split(":", 1)
                    raw[_normalize_text(key)] = value
    elif isinstance(weights, dict):
        raw = weights
    else:
        raw = {}
    result = {}
    for dim in dimensions:
        result[dim] = max(0.0, _safe_float(raw.get(dim, DEFAULT_RAG_LLM_WEIGHTS.get(dim, 1.0)), 1.0))
    if sum(result.values()) <= 0.0:
        result = {dim: 1.0 for dim in dimensions}
    return result


def _build_rag_llm_batch_messages(
    dimension,
    src_text,
    src_lang,
    tgt_lang,
    examples,
    candidate_texts,
    max_examples=8,
):
    examples_block = _format_examples_block(examples, max_examples=max_examples)
    candidates_block = "\n".join(
        f"[{idx}] {candidate}" for idx, candidate in enumerate(candidate_texts)
    )
    dimension_prompt = _RAG_LLM_DIMENSION_PROMPTS[dimension]
    user_content = (
        "You are judging machine translation candidates for a RAG/few-shot MT training reward.\n"
        f"Dimension: {dimension}\n"
        f"Dimension rubric: {dimension_prompt}\n\n"
        f"Source language: {src_lang or 'unknown'}\n"
        f"Target language: {tgt_lang or 'unknown'}\n\n"
        "Current source text:\n"
        f"```{src_text}```\n\n"
        "Retrieved translation examples from the prompt / extra_info.examples:\n"
        f"```{examples_block}```\n\n"
        "Candidate translations to score:\n"
        f"```{candidates_block}```\n\n"
        "Scoring scale for this single dimension:\n"
        "5 = excellent for this dimension.\n"
        "4 = good, only minor issues.\n"
        "3 = acceptable but clearly imperfect.\n"
        "2 = weak, important issue exists.\n"
        "1 = poor.\n"
        "0 = unusable for this dimension, wrong language, empty, unrelated, or harmful copying when applicable.\n\n"
        "Return JSON only, no markdown. Required schema:\n"
        '{"scores":[{"index":0,"score":0-5},{"index":1,"score":0-5}],"reason":"brief"}\n'
        "Return exactly one score object per candidate index. Do not add extra keys inside scores."
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a strict MT reward judge. You only output valid JSON. "
                "If uncertain, still return numeric scores for every candidate."
            ),
        },
        {"role": "user", "content": user_content},
    ]


def parse_rag_llm_scores(answer_text, expected_len):
    expected_len = int(expected_len)
    if expected_len <= 0:
        return []
    text = _normalize_text(answer_text)
    scores = [None] * expected_len

    def _score_value(value):
        try:
            score = float(value)
        except (TypeError, ValueError):
            return None
        if score < 0.0:
            score = 0.0
        if score > 5.0:
            score = 5.0
        return score

    try:
        data = json.loads(_extract_json_object(text))
        raw_scores = data.get("scores", data.get("results", data)) if isinstance(data, dict) else data
        if isinstance(raw_scores, list):
            if all(not isinstance(item, dict) for item in raw_scores):
                for idx, value in enumerate(raw_scores[:expected_len]):
                    scores[idx] = _score_value(value)
            else:
                for fallback_idx, item in enumerate(raw_scores):
                    if not isinstance(item, dict):
                        continue
                    try:
                        idx = int(item.get("index", fallback_idx))
                    except (TypeError, ValueError):
                        continue
                    if idx < 0 or idx >= expected_len:
                        continue
                    value = item.get("score", item.get("overall_score", item.get("translation_score")))
                    score = _score_value(value)
                    if score is not None:
                        scores[idx] = score
        elif isinstance(raw_scores, dict):
            for key, value in raw_scores.items():
                match = re.search(r"\d+", str(key))
                if not match:
                    continue
                idx = int(match.group(0))
                if 0 <= idx < expected_len:
                    score = _score_value(value)
                    if score is not None:
                        scores[idx] = score
        if all(score is not None for score in scores):
            return scores
    except Exception:
        pass

    for idx_text, score_text in re.findall(
        r'"?index"?\s*[:=]\s*(\d+).*?"?score"?\s*[:=]\s*([0-5](?:\.\d+)?)\b',
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        idx = int(idx_text)
        if 0 <= idx < expected_len:
            scores[idx] = _score_value(score_text)

    if not all(score is not None for score in scores):
        simple_scores = [_score_value(value) for value in re.findall(r"\b[0-5](?:\.\d+)?\b", text)]
        simple_scores = [score for score in simple_scores if score is not None]
        if len(simple_scores) >= expected_len:
            for idx in range(expected_len):
                if scores[idx] is None:
                    scores[idx] = simple_scores[idx]
    return scores


def _call_compass_rag_llm_batch_with_retries(
    messages,
    api_key,
    base_url,
    model,
    expected_len,
    timeout,
    max_tokens,
    temperature,
    max_retries,
    retry_sleep,
    retry_backoff,
    rate_limit_per_minute,
):
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            answer_text, finish_reason = _call_compass_once(
                messages=messages,
                api_key=api_key,
                base_url=base_url,
                model=model,
                timeout=timeout,
                max_tokens=max_tokens,
                temperature=temperature,
                rate_limit_per_minute=rate_limit_per_minute,
            )
            raw_scores = parse_rag_llm_scores(answer_text, expected_len)
            if len(raw_scores) == expected_len and all(score is not None for score in raw_scores):
                return raw_scores, answer_text, finish_reason, ""
            last_error = f"Cannot parse {expected_len} RAG LLM scores from answer: {_truncate_text(answer_text, 500)}"
        except Exception as exc:
            last_error = str(exc)

        if attempt < max_retries:
            sleep_seconds = retry_sleep * (retry_backoff ** attempt)
            time.sleep(max(0.0, sleep_seconds))

    return None, "", "", last_error


def compute_rag_llm_reward_batch(
    src_text,
    tgt_lang,
    candidate_texts,
    examples=None,
    src_lang="",
    api_key=None,
    base_url=None,
    model=None,
    timeout=DEFAULT_LLM_TIMEOUT,
    max_retries=DEFAULT_LLM_MAX_RETRIES,
    retry_sleep=DEFAULT_LLM_RETRY_SLEEP,
    retry_backoff=DEFAULT_LLM_RETRY_BACKOFF,
    max_tokens=DEFAULT_LLM_MAX_TOKENS,
    temperature=DEFAULT_LLM_TEMPERATURE,
    rate_limit_per_minute=DEFAULT_LLM_RATE_LIMIT_PER_MINUTE,
    cache_size=DEFAULT_LLM_CACHE_SIZE,
    dimensions=DEFAULT_RAG_LLM_DIMENSIONS,
    dimension_weights=None,
    max_examples=8,
    dimension_max_workers=None,
):
    src_text = _normalize_text(src_text)
    src_lang = _normalize_text(src_lang)
    tgt_lang = _normalize_text(tgt_lang)
    candidate_texts = [_normalize_text(candidate) for candidate in candidate_texts]
    num_candidates = len(candidate_texts)
    if num_candidates <= 0:
        return []

    api_key = api_key or os.environ.get("COMPASS_API_KEY") or DEFAULT_COMPASS_API_KEY
    base_url = base_url or os.environ.get("COMPASS_BASE_URL") or DEFAULT_COMPASS_BASE_URL
    model = model or os.environ.get("COMPASS_MODEL") or DEFAULT_COMPASS_MODEL
    timeout = _safe_float(timeout, DEFAULT_LLM_TIMEOUT)
    max_retries = _safe_int(max_retries, DEFAULT_LLM_MAX_RETRIES)
    retry_sleep = _safe_float(retry_sleep, DEFAULT_LLM_RETRY_SLEEP)
    retry_backoff = max(1.0, _safe_float(retry_backoff, DEFAULT_LLM_RETRY_BACKOFF))
    max_tokens = _safe_int(max_tokens, DEFAULT_LLM_MAX_TOKENS)
    temperature = _safe_float(temperature, DEFAULT_LLM_TEMPERATURE)
    rate_limit_per_minute = _safe_int(rate_limit_per_minute, DEFAULT_LLM_RATE_LIMIT_PER_MINUTE)
    cache_size = _safe_int(cache_size, DEFAULT_LLM_CACHE_SIZE)
    max_examples = _safe_int(max_examples, 8)
    dimensions = _normalize_rag_dimensions(dimensions)
    dimension_weights = _normalize_rag_weights(dimension_weights, dimensions)
    dimension_max_workers = _safe_int(dimension_max_workers, len(dimensions))
    dimension_max_workers = max(1, min(len(dimensions), dimension_max_workers))
    normalized_examples = _coerce_examples(examples, max_examples=max_examples)

    def _empty_result(error="", finish_reason="", cache_hit=0.0):
        result = {
            "rag_llm_score": 0.0,
            "rag_llm_available": 0.0,
            "rag_llm_unavailable": 1.0,
            "rag_llm_error": str(error),
            "rag_llm_finish_reason": str(finish_reason),
            "rag_llm_model": model,
            "rag_llm_cache_hit": float(cache_hit),
        }
        for dim in DEFAULT_RAG_LLM_DIMENSIONS:
            result[f"rag_llm_{dim}_score"] = 0.0
            result[f"rag_llm_{dim}_available"] = 0.0
            result[f"rag_llm_{dim}_raw"] = -1.0
        return result

    if not src_text:
        return [_empty_result("missing src_text") for _ in candidate_texts]

    cache_key = (
        "rag_llm_batch",
        model,
        src_lang,
        tgt_lang,
        src_text,
        tuple((item.get("source", ""), item.get("translation", "")) for item in normalized_examples),
        tuple(candidate_texts),
        tuple(dimensions),
        tuple((dim, dimension_weights.get(dim, 0.0)) for dim in dimensions),
    )
    cached = _cache_get(cache_key)
    if cached is not None:
        cached_results = cached.get("results")
        if isinstance(cached_results, list) and len(cached_results) == num_candidates:
            return [dict(item, rag_llm_cache_hit=1.0) for item in cached_results]

    def _call_dimension(dim):
        messages = _build_rag_llm_batch_messages(
            dimension=dim,
            src_text=src_text,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            examples=normalized_examples,
            candidate_texts=candidate_texts,
            max_examples=max_examples,
        )
        raw_scores, _, finish_reason, error = _call_compass_rag_llm_batch_with_retries(
            messages=messages,
            api_key=api_key,
            base_url=base_url,
            model=model,
            expected_len=num_candidates,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
            retry_sleep=retry_sleep,
            retry_backoff=retry_backoff,
            rate_limit_per_minute=rate_limit_per_minute,
        )
        return dim, raw_scores, finish_reason, error

    per_dim_scores = {}
    per_dim_errors = {}
    per_dim_finish = {}
    if len(dimensions) <= 1 or dimension_max_workers <= 1:
        for dim in dimensions:
            dim, raw_scores, finish_reason, error = _call_dimension(dim)
            per_dim_scores[dim] = raw_scores
            per_dim_errors[dim] = error
            per_dim_finish[dim] = finish_reason
    else:
        with ThreadPoolExecutor(max_workers=dimension_max_workers) as executor:
            futures = {executor.submit(_call_dimension, dim): dim for dim in dimensions}
            for future in as_completed(futures):
                dim = futures[future]
                try:
                    dim, raw_scores, finish_reason, error = future.result()
                except Exception as exc:
                    raw_scores, finish_reason, error = None, "", str(exc)
                per_dim_scores[dim] = raw_scores
                per_dim_errors[dim] = error
                per_dim_finish[dim] = finish_reason

    results = []
    for cand_idx in range(num_candidates):
        weighted_sum = 0.0
        weight_sum = 0.0
        available_dims = 0
        errors = []
        finish_reasons = []
        result = _empty_result()
        for dim in dimensions:
            raw_scores = per_dim_scores.get(dim)
            raw_score = None
            if isinstance(raw_scores, list) and cand_idx < len(raw_scores):
                raw_score = raw_scores[cand_idx]
            if raw_score is None:
                errors.append(f"{dim}:{per_dim_errors.get(dim) or 'missing score'}")
                continue
            norm_score = _clip01(float(raw_score) / 5.0)
            weight = dimension_weights.get(dim, 1.0)
            weighted_sum += norm_score * weight
            weight_sum += weight
            available_dims += 1
            result[f"rag_llm_{dim}_score"] = float(norm_score)
            result[f"rag_llm_{dim}_available"] = 1.0
            result[f"rag_llm_{dim}_raw"] = float(raw_score)
            finish_reasons.append(f"{dim}:{per_dim_finish.get(dim, '')}")
        if weight_sum > 0.0 and available_dims > 0:
            result["rag_llm_score"] = float(weighted_sum / weight_sum)
            result["rag_llm_available"] = 1.0
            result["rag_llm_unavailable"] = 0.0
        result["rag_llm_error"] = "; ".join(errors)
        result["rag_llm_finish_reason"] = "; ".join(finish_reasons)
        result["rag_llm_model"] = model
        result["rag_llm_available_dims"] = float(available_dims)
        result["rag_llm_total_dims"] = float(len(dimensions))
        results.append(result)

    _cache_set(cache_key, {"results": results}, cache_size)
    return results


def compute_llm_reward(
    solution_str,
    ground_truth,
    extra_info,
    api_key=None,
    base_url=None,
    model=None,
    timeout=DEFAULT_LLM_TIMEOUT,
    max_retries=DEFAULT_LLM_MAX_RETRIES,
    retry_sleep=DEFAULT_LLM_RETRY_SLEEP,
    retry_backoff=DEFAULT_LLM_RETRY_BACKOFF,
    max_tokens=DEFAULT_LLM_MAX_TOKENS,
    temperature=DEFAULT_LLM_TEMPERATURE,
    rate_limit_per_minute=DEFAULT_LLM_RATE_LIMIT_PER_MINUTE,
    cache_size=DEFAULT_LLM_CACHE_SIZE,
):
    src_text, src_lang, tgt_lang, reference_text, target_text = _extract_fields(
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
    )

    if not target_text:
        return {
            "llm_score": 0.0,
            "llm_score_raw": 1.0,
            "llm_available": 1.0,
            "llm_unavailable": 0.0,
            "llm_error": "",
            "llm_finish_reason": "empty_target_default",
            "llm_model": model or DEFAULT_COMPASS_MODEL,
        }

    if not src_text:
        return {
            "llm_score": 0.0,
            "llm_score_raw": -1.0,
            "llm_available": 0.0,
            "llm_unavailable": 1.0,
            "llm_error": "missing src_text",
            "llm_finish_reason": "",
            "llm_model": model or DEFAULT_COMPASS_MODEL,
        }

    src_tgt_lang_different = bool(src_lang and tgt_lang and _normalize_compare_text(src_lang) != _normalize_compare_text(tgt_lang))
    reference_differs_from_source = bool(reference_text and not _same_nonempty_text(reference_text, src_text))
    if _same_nonempty_text(target_text, src_text) and (src_tgt_lang_different or reference_differs_from_source):
        return {
            "llm_score": 0.0,
            "llm_score_raw": 1.0,
            "llm_available": 1.0,
            "llm_unavailable": 0.0,
            "llm_error": "",
            "llm_finish_reason": "source_copy_default",
            "llm_model": model or DEFAULT_COMPASS_MODEL,
        }

    api_key = api_key or os.environ.get("COMPASS_API_KEY") or DEFAULT_COMPASS_API_KEY
    base_url = base_url or os.environ.get("COMPASS_BASE_URL") or DEFAULT_COMPASS_BASE_URL
    model = model or os.environ.get("COMPASS_MODEL") or DEFAULT_COMPASS_MODEL
    timeout = _safe_float(timeout, DEFAULT_LLM_TIMEOUT)
    max_retries = _safe_int(max_retries, DEFAULT_LLM_MAX_RETRIES)
    retry_sleep = _safe_float(retry_sleep, DEFAULT_LLM_RETRY_SLEEP)
    retry_backoff = max(1.0, _safe_float(retry_backoff, DEFAULT_LLM_RETRY_BACKOFF))
    max_tokens = _safe_int(max_tokens, DEFAULT_LLM_MAX_TOKENS)
    temperature = _safe_float(temperature, DEFAULT_LLM_TEMPERATURE)
    rate_limit_per_minute = _safe_int(rate_limit_per_minute, DEFAULT_LLM_RATE_LIMIT_PER_MINUTE)
    cache_size = _safe_int(cache_size, DEFAULT_LLM_CACHE_SIZE)

    cache_key = (
        model,
        src_lang,
        tgt_lang,
        src_text,
        reference_text,
        target_text,
    )
    cached = _cache_get(cache_key)
    if cached is not None:
        cached["llm_cache_hit"] = 1.0
        return cached

    messages = _build_messages(
        src_text=src_text,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        reference_text=reference_text,
        target_text=target_text,
    )
    raw_score, answer_text, finish_reason, error = _call_compass_with_retries(
        messages=messages,
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
        max_retries=max_retries,
        retry_sleep=retry_sleep,
        retry_backoff=retry_backoff,
        rate_limit_per_minute=rate_limit_per_minute,
    )

    if raw_score is None:
        result = {
            "llm_score": 0.0,
            "llm_score_raw": -1.0,
            "llm_available": 0.0,
            "llm_unavailable": 1.0,
            "llm_error": error,
            "llm_finish_reason": finish_reason,
            "llm_model": model,
            "llm_cache_hit": 0.0,
        }
        return result

    result = {
        "llm_score": float(_normalize_raw_score(raw_score)),
        "llm_score_raw": float(raw_score),
        "llm_available": 1.0,
        "llm_unavailable": 0.0,
        "llm_error": "",
        "llm_finish_reason": finish_reason,
        "llm_model": model,
        "llm_cache_hit": 0.0,
    }
    _cache_set(cache_key, result, cache_size)
    return result


def compute_llm_reward_batch(
    src_text,
    tgt_lang,
    candidate_texts,
    src_lang="",
    reference_text="",
    rejected_text="",
    api_key=None,
    base_url=None,
    model=None,
    timeout=DEFAULT_LLM_TIMEOUT,
    max_retries=DEFAULT_LLM_MAX_RETRIES,
    retry_sleep=DEFAULT_LLM_RETRY_SLEEP,
    retry_backoff=DEFAULT_LLM_RETRY_BACKOFF,
    max_tokens=DEFAULT_LLM_MAX_TOKENS,
    temperature=DEFAULT_LLM_TEMPERATURE,
    rate_limit_per_minute=DEFAULT_LLM_RATE_LIMIT_PER_MINUTE,
    cache_size=DEFAULT_LLM_CACHE_SIZE,
):
    src_text = _normalize_text(src_text)
    src_lang = _normalize_text(src_lang)
    tgt_lang = _normalize_text(tgt_lang)
    reference_text = _normalize_text(reference_text)
    rejected_text = _normalize_text(rejected_text)
    candidate_texts = [_normalize_text(candidate) for candidate in candidate_texts]
    num_candidates = len(candidate_texts)
    if num_candidates <= 0:
        return []

    api_key = api_key or os.environ.get("COMPASS_API_KEY") or DEFAULT_COMPASS_API_KEY
    base_url = base_url or os.environ.get("COMPASS_BASE_URL") or DEFAULT_COMPASS_BASE_URL
    model = model or os.environ.get("COMPASS_MODEL") or DEFAULT_COMPASS_MODEL
    timeout = _safe_float(timeout, DEFAULT_LLM_TIMEOUT)
    max_retries = _safe_int(max_retries, DEFAULT_LLM_MAX_RETRIES)
    retry_sleep = _safe_float(retry_sleep, DEFAULT_LLM_RETRY_SLEEP)
    retry_backoff = max(1.0, _safe_float(retry_backoff, DEFAULT_LLM_RETRY_BACKOFF))
    max_tokens = _safe_int(max_tokens, DEFAULT_LLM_MAX_TOKENS)
    temperature = _safe_float(temperature, DEFAULT_LLM_TEMPERATURE)
    rate_limit_per_minute = _safe_int(rate_limit_per_minute, DEFAULT_LLM_RATE_LIMIT_PER_MINUTE)
    cache_size = _safe_int(cache_size, DEFAULT_LLM_CACHE_SIZE)

    if not src_text:
        return [
            {
                "llm_score": 0.0,
                "llm_score_raw": -1.0,
                "llm_available": 0.0,
                "llm_unavailable": 1.0,
                "llm_error": "missing src_text",
                "llm_finish_reason": "",
                "llm_model": model,
                "llm_cache_hit": 0.0,
            }
            for _ in candidate_texts
        ]

    cache_key = (
        "batch",
        model,
        src_lang,
        tgt_lang,
        src_text,
        reference_text,
        rejected_text,
        tuple(candidate_texts),
    )
    cached = _cache_get(cache_key)
    if cached is not None:
        cached_results = cached.get("results")
        if isinstance(cached_results, list) and len(cached_results) == num_candidates:
            return [dict(item, llm_cache_hit=1.0) for item in cached_results]

    src_tgt_lang_different = bool(src_lang and tgt_lang and _normalize_compare_text(src_lang) != _normalize_compare_text(tgt_lang))
    reference_differs_from_source = bool(reference_text and not _same_nonempty_text(reference_text, src_text))
    local_override_scores = [None] * num_candidates
    external_indices = []
    external_candidates = []
    for idx, candidate in enumerate(candidate_texts):
        if not candidate:
            local_override_scores[idx] = 1
        elif _same_nonempty_text(candidate, src_text) and (src_tgt_lang_different or reference_differs_from_source):
            local_override_scores[idx] = 1
        else:
            external_indices.append(idx)
            external_candidates.append(candidate)

    raw_scores = [None] * num_candidates
    finish_reason = ""
    error = ""
    for idx, score in enumerate(local_override_scores):
        if score is not None:
            raw_scores[idx] = score

    if external_candidates:
        messages = _build_batch_messages(
            src_text=src_text,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            reference_text=reference_text,
            rejected_text=rejected_text,
            candidate_texts=external_candidates,
        )
        external_scores, _, finish_reason, error = _call_compass_batch_with_retries(
            messages=messages,
            api_key=api_key,
            base_url=base_url,
            model=model,
            expected_len=len(external_candidates),
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
            retry_sleep=retry_sleep,
            retry_backoff=retry_backoff,
            rate_limit_per_minute=rate_limit_per_minute,
        )
        if external_scores is not None:
            for local_idx, score in zip(external_indices, external_scores, strict=True):
                raw_scores[local_idx] = score

    results = []
    for idx, raw_score in enumerate(raw_scores):
        if raw_score is None:
            results.append(
                {
                    "llm_score": 0.0,
                    "llm_score_raw": -1.0,
                    "llm_available": 0.0,
                    "llm_unavailable": 1.0,
                    "llm_error": error or "missing LLM score",
                    "llm_finish_reason": finish_reason,
                    "llm_model": model,
                    "llm_cache_hit": 0.0,
                }
            )
            continue

        local_reason = ""
        if local_override_scores[idx] == 1:
            local_reason = "local_hard_rule_default"
        results.append(
            {
                "llm_score": float(_normalize_raw_score(raw_score)),
                "llm_score_raw": float(raw_score),
                "llm_available": 1.0,
                "llm_unavailable": 0.0,
                "llm_error": "",
                "llm_finish_reason": local_reason or finish_reason,
                "llm_model": model,
                "llm_cache_hit": 0.0,
            }
        )

    _cache_set(cache_key, {"results": results}, cache_size)
    return results


def compute_type_reward_batch(
    src_text,
    tgt_lang,
    candidate_texts,
    expected_type,
    src_lang="",
    api_key=None,
    base_url=None,
    model=None,
    timeout=DEFAULT_LLM_TIMEOUT,
    max_retries=DEFAULT_LLM_MAX_RETRIES,
    retry_sleep=DEFAULT_LLM_RETRY_SLEEP,
    retry_backoff=DEFAULT_LLM_RETRY_BACKOFF,
    max_tokens=512,
    temperature=DEFAULT_LLM_TEMPERATURE,
    rate_limit_per_minute=DEFAULT_LLM_RATE_LIMIT_PER_MINUTE,
    cache_size=DEFAULT_LLM_CACHE_SIZE,
    reward_bonus=DEFAULT_TYPE_REWARD_BONUS,
    type_labels=DEFAULT_TYPE_LABELS,
):
    src_text = _normalize_text(src_text)
    src_lang = _normalize_text(src_lang)
    tgt_lang = _normalize_text(tgt_lang)
    candidate_texts = [_normalize_text(candidate) for candidate in candidate_texts]
    num_candidates = len(candidate_texts)
    if num_candidates <= 0:
        return []

    api_key = api_key or os.environ.get("COMPASS_API_KEY") or DEFAULT_COMPASS_API_KEY
    base_url = base_url or os.environ.get("COMPASS_BASE_URL") or DEFAULT_COMPASS_BASE_URL
    model = model or os.environ.get("COMPASS_MODEL") or DEFAULT_COMPASS_MODEL
    timeout = _safe_float(timeout, DEFAULT_LLM_TIMEOUT)
    max_retries = _safe_int(max_retries, DEFAULT_LLM_MAX_RETRIES)
    retry_sleep = _safe_float(retry_sleep, DEFAULT_LLM_RETRY_SLEEP)
    retry_backoff = max(1.0, _safe_float(retry_backoff, DEFAULT_LLM_RETRY_BACKOFF))
    max_tokens = _safe_int(max_tokens, 512)
    temperature = _safe_float(temperature, DEFAULT_LLM_TEMPERATURE)
    rate_limit_per_minute = _safe_int(rate_limit_per_minute, DEFAULT_LLM_RATE_LIMIT_PER_MINUTE)
    cache_size = _safe_int(cache_size, DEFAULT_LLM_CACHE_SIZE)
    reward_bonus = _safe_float(reward_bonus, DEFAULT_TYPE_REWARD_BONUS)
    type_labels = _normalize_type_labels(type_labels)
    expected_label = normalize_type_label(expected_type)

    def _result(predicted_label="", available=0.0, error="", finish_reason="", cache_hit=0.0):
        matched = bool(expected_label and predicted_label and predicted_label == expected_label)
        return {
            "type_score": 1.0 if matched else 0.0,
            "type_reward_bonus": float(reward_bonus if matched else 0.0),
            "type_expected": expected_label or _normalize_text(expected_type),
            "type_predicted": predicted_label,
            "type_available": float(available),
            "type_unavailable": 0.0 if available else 1.0,
            "type_error": str(error),
            "type_finish_reason": str(finish_reason),
            "type_model": model,
            "type_cache_hit": float(cache_hit),
        }

    if not expected_label:
        return [_result(error="missing expected type", finish_reason="missing_expected_type") for _ in candidate_texts]
    if not src_text:
        return [_result(error="missing src_text") for _ in candidate_texts]

    cache_key = (
        "type_batch",
        model,
        src_lang,
        tgt_lang,
        src_text,
        expected_label,
        tuple(candidate_texts),
        tuple(_normalize_text(label) for label in type_labels),
    )
    cached = _cache_get(cache_key)
    if cached is not None:
        cached_results = cached.get("results")
        if isinstance(cached_results, list) and len(cached_results) == num_candidates:
            return [dict(item, type_cache_hit=1.0) for item in cached_results]

    messages = _build_type_batch_messages(
        src_text=src_text,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        candidate_texts=candidate_texts,
        type_labels=type_labels,
    )
    predicted_labels, _, finish_reason, error = _call_compass_type_batch_with_retries(
        messages=messages,
        api_key=api_key,
        base_url=base_url,
        model=model,
        expected_len=num_candidates,
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
        max_retries=max_retries,
        retry_sleep=retry_sleep,
        retry_backoff=retry_backoff,
        rate_limit_per_minute=rate_limit_per_minute,
    )
    if predicted_labels is None:
        return [_result(error=error or "missing type labels", finish_reason=finish_reason) for _ in candidate_texts]

    results = [
        _result(predicted_label=predicted_label, available=1.0, finish_reason=finish_reason)
        for predicted_label in predicted_labels
    ]
    _cache_set(cache_key, {"results": results}, cache_size)
    return results


if __name__ == "__main__":
    result = compute_llm_reward_batch(
        src_text="I want to return this item.",
        src_lang="English",
        tgt_lang="Indonesian",
        reference_text="Saya ingin mengembalikan barang ini.",
        rejected_text="Saya ingin membeli barang ini.",
        candidate_texts=[
            "Saya ingin mengembalikan barang ini.",
            "Saya ingin membeli barang ini.",
            "I want to return this item.",
            "",
        ],
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))

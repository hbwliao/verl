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


# DEFAULT_COMPASS_API_KEY = "6bec6cd2351b974ab88d9b927324596005f6a751028b5398b5c34709306a80d6"
DEFAULT_COMPASS_API_KEY = "TVBJRF9NVDpvR0J0SlhXV25iOW9H"
DEFAULT_COMPASS_BASE_URL = "https://compass.llm.shopee.io/compass-api/v1"
DEFAULT_COMPASS_MODEL = "gemini-2.5-flash"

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
    raw_score = _safe_float(raw_score, 1.0)
    if raw_score < 1.0:
        raw_score = 1.0
    if raw_score > 4.0:
        raw_score = 4.0
    return (raw_score - 1.0) / 3.0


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
        "4 = excellent translation: accurate meaning, fluent, correct target language, no important omissions/additions.\n"
        "3 = usable translation: mostly correct, minor fluency or wording issues.\n"
        "2 = flawed translation: understandable but has important semantic, omission/addition, fluency, or terminology errors.\n"
        "1 = bad translation: wrong target language, untranslated, empty, hallucinated, or meaning is mostly wrong.\n\n"
        "Return JSON only, no markdown. Required schema:\n"
        "{\"overall_score\": 1|2|3|4, \"target_language_correct\": true|false, \"reason\": \"short reason\"}"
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
        "4 = excellent translation: accurate meaning, fluent, correct target language, no important omissions/additions.\n"
        "3 = usable translation: mostly correct, minor fluency or wording issues.\n"
        "2 = flawed translation: understandable but has important semantic, omission/addition, fluency, or terminology errors.\n"
        "1 = bad translation: wrong target language, untranslated, empty, hallucinated, or meaning is mostly wrong.\n\n"
        "Return JSON only, no markdown. Required schema:\n"
        "{\"scores\": [{\"index\": 0, \"overall_score\": 1|2|3|4, "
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
                if 1 <= score <= 4:
                    return score
    except Exception:
        pass

    patterns = [
        r'"?(?:overall_score|score|translation_score)"?\s*[:=]\s*([1-4])\b',
        r"\boverall\s+score\s*(?:is|:|=)?\s*([1-4])\b",
        r"\bscore\s*(?:is|:|=)?\s*([1-4])\b",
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
                    if 1 <= score <= 4:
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
                    if 1 <= score <= 4:
                        if item.get("target_language_correct") is False:
                            score = min(score, 1)
                        scores[idx] = score
        if all(score is not None for score in scores):
            return scores
    except Exception:
        pass

    for idx, score_text in re.findall(
        r'"?index"?\s*[:=]\s*(\d+).*?"?(?:overall_score|score|translation_score)"?\s*[:=]\s*([1-4])\b',
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        idx = int(idx)
        if 0 <= idx < expected_len:
            scores[idx] = int(score_text)
    return scores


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

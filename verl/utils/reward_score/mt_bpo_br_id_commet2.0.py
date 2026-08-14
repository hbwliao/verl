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
import math
import queue
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu


LANGUAGE_CODE_TO_NAME = {
    "pt": "Brazilian Portuguese",
    "id": "Indonesian",
    "ms": "Indonesian",
    "en": "English",
}

DEFAULT_LANGUAGE_DETECT_URL = "http://api.mt.shopee.io/language/translate/v3/detection/detect"
DEFAULT_LANGUAGE_TIMEOUT = 8.0
DEFAULT_LANGUAGE_MAX_RETRIES = 1
DEFAULT_LANGUAGE_RETRY_SLEEP = 0.8
DEFAULT_LANGUAGE_MAX_CONCURRENCY = 8
DEFAULT_LANGUAGE_CACHE_SIZE = 4096
DEFAULT_LANGUAGE_BATCH_SIZE = 64
DEFAULT_LANGUAGE_BATCH_WAIT_MS = 30.0
DEFAULT_LANGUAGE_QUEUE_SIZE = 8192
DEFAULT_SHORT_TEXT_MAX_SRC_LEN = 2
DEFAULT_SHORT_TEXT_MAX_EXTRA_TOKENS = 1
DEFAULT_SHORT_TEXT_LENGTH_PENALTY = -3.0
DEFAULT_DISABLE_LANGUAGE_REWARD_FOR_SHORT_TEXT = True
DEFAULT_COMMET_RAW_MIN = 0.0
DEFAULT_COMMET_RAW_MID = 0.5
DEFAULT_COMMET_RAW_MAX = 1.0
DEFAULT_COMMET_REWARD_MIN = -5.0
DEFAULT_COMMET_REWARD_MID = 0.0
DEFAULT_COMMET_REWARD_MAX = 2.0
DEFAULT_COMMET_NEGATIVE_CURVE_STRENGTH = 9.0
DEFAULT_EMPTY_TARGET_COMMET_RAW_SCORE = 0.1

_LANGUAGE_CACHE = OrderedDict()
_LANGUAGE_CACHE_LOCK = threading.Lock()
_LANGUAGE_BATCHERS = {}
_LANGUAGE_BATCHERS_LOCK = threading.Lock()


def _normalize_text(value):
    return str(value or "").strip()


def _normalize_lang(value):
    return " ".join(str(value or "").strip().lower().split())


def _get_cached_language(cache_key):
    with _LANGUAGE_CACHE_LOCK:
        value = _LANGUAGE_CACHE.get(cache_key)
        if value is None:
            return None
        _LANGUAGE_CACHE.move_to_end(cache_key)
        return value


def _set_cached_language(cache_key, value, cache_size):
    cache_size = max(0, int(cache_size))
    if cache_size <= 0:
        return
    with _LANGUAGE_CACHE_LOCK:
        _LANGUAGE_CACHE[cache_key] = value
        _LANGUAGE_CACHE.move_to_end(cache_key)
        while len(_LANGUAGE_CACHE) > cache_size:
            _LANGUAGE_CACHE.popitem(last=False)


def _parse_detected_languages(response, expected_len):
    if not isinstance(response, dict):
        raise ValueError(f"Unsupported language detection response type: {type(response)}")
    detection = response.get("detection")
    if not isinstance(detection, list) or not detection:
        raise ValueError(f"Cannot find detection list in response: {response}")
    if len(detection) != expected_len:
        raise ValueError(
            f"Language detection result length mismatch: expected={expected_len}, got={len(detection)}, response={response}"
        )

    languages = []
    for idx, item in enumerate(detection):
        if not isinstance(item, dict):
            raise ValueError(f"Unsupported detection[{idx}] type: {type(item)}")
        language = item.get("language")
        if not language:
            raise ValueError(f"Cannot find detection[{idx}]['language'] in response: {response}")
        languages.append(str(language))
    return languages


def _call_language_detection_batch(language_detect_url, texts, timeout):
    normalized_texts = [_normalize_text(text) for text in texts]
    request_id = str(uuid.uuid4())
    payload = {
        "request_id": request_id,
        "text": normalized_texts,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        language_detect_url,
        data=body,
        headers={
            "Accept": "application/json",
            "Connection": "close",
            "Content-Type": "application/json",
            "User-Agent": "verl-reward-language-detector/1.0",
            "x-request-id": request_id,
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=float(timeout)) as response:
        response_body = response.read().decode("utf-8")
    return _parse_detected_languages(json.loads(response_body), expected_len=len(normalized_texts))


class _LanguageDetectionBatcher:
    def __init__(
        self,
        language_detect_url,
        timeout,
        max_concurrency,
        batch_size,
        batch_wait_ms,
        queue_size,
        cache_size,
    ):
        self.language_detect_url = str(language_detect_url)
        self.timeout = float(timeout)
        self.max_concurrency = max(1, int(max_concurrency))
        self.batch_size = max(1, int(batch_size))
        self.batch_wait_seconds = max(0.0, float(batch_wait_ms) / 1000.0)
        self.cache_size = max(0, int(cache_size))
        self.queue = queue.Queue(maxsize=max(1, int(queue_size)))

        for idx in range(self.max_concurrency):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"language-detect-batcher-{idx}",
                daemon=True,
            )
            worker.start()

    def detect(self, text):
        normalized_text = _normalize_text(text)
        cache_key = (self.language_detect_url, normalized_text)
        cached_language = _get_cached_language(cache_key)
        if cached_language is not None:
            return cached_language

        future = Future()
        try:
            self.queue.put((normalized_text, future), timeout=self.timeout)
        except queue.Full as exc:
            raise TimeoutError(f"Language detection queue is full after waiting {self.timeout}s") from exc

        wait_timeout = self.timeout + self.batch_wait_seconds + 2.0
        try:
            return future.result(timeout=wait_timeout)
        except FutureTimeoutError as exc:
            raise TimeoutError(f"Language detection batch future timed out after {wait_timeout:.2f}s") from exc

    def _worker_loop(self):
        while True:
            first_item = self.queue.get()
            batch = [first_item]
            deadline = time.monotonic() + self.batch_wait_seconds

            while len(batch) < self.batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self.queue.get(timeout=remaining))
                except queue.Empty:
                    break

            self._process_batch(batch)

    def _process_batch(self, batch):
        texts = [item[0] for item in batch]
        futures = [item[1] for item in batch]
        try:
            languages = _call_language_detection_batch(self.language_detect_url, texts, self.timeout)
            for text, future, language in zip(texts, futures, languages, strict=True):
                _set_cached_language((self.language_detect_url, text), language, self.cache_size)
                future.set_result(language)
        except Exception as exc:
            for future in futures:
                future.set_exception(exc)


def _get_language_batcher(
    language_detect_url,
    timeout,
    max_concurrency,
    batch_size,
    batch_wait_ms,
    queue_size,
    cache_size,
):
    key = (
        str(language_detect_url),
        float(timeout),
        int(max_concurrency),
        int(batch_size),
        float(batch_wait_ms),
        int(queue_size),
        int(cache_size),
    )
    with _LANGUAGE_BATCHERS_LOCK:
        batcher = _LANGUAGE_BATCHERS.get(key)
        if batcher is None:
            batcher = _LanguageDetectionBatcher(
                language_detect_url=language_detect_url,
                timeout=timeout,
                max_concurrency=max_concurrency,
                batch_size=batch_size,
                batch_wait_ms=batch_wait_ms,
                queue_size=queue_size,
                cache_size=cache_size,
            )
            _LANGUAGE_BATCHERS[key] = batcher
        return batcher


def bleu_reward(pred, answer):
    pred = _normalize_text(pred)
    answer = _normalize_text(answer)

    if not pred or not answer:
        return None

    try:
        ref_tokens = [answer.split()]
        cand_tokens = pred.split()
        smooth_fn = SmoothingFunction().method4
        return float(
            sentence_bleu(
                ref_tokens,
                cand_tokens,
                weights=(0.25, 0.25, 0.25, 0.25),
                smoothing_function=smooth_fn,
            )
        )
    except Exception as exc:
        print(f"BLEU compute failed: {exc}")
        return None


def _first_non_empty(mapping, keys, default=None):
    for key in keys:
        value = mapping.get(key)
        if value is not None and str(value).strip():
            return value
    return default


def _extract_commet_fields(extra_info):
    src_lang = _first_non_empty(extra_info, ("src_lang",), "")
    tgt_lang = _first_non_empty(extra_info, ("tgt_lang",), "")
    src_text = _first_non_empty(
        extra_info,
        ("src_text", "source_text", "source", "raw_source", "input", "query"),
        "",
    )
    if not str(src_text).strip():
        raise ValueError(
            "COMET source text is missing. Expected one of extra_info['src_text'], "
            "extra_info['source_text'], extra_info['source'], extra_info['raw_source'], "
            "extra_info['input'], or extra_info['query']."
        )
    return str(src_lang), str(tgt_lang), str(src_text)


def _parse_commet_score(response):
    if isinstance(response, (int, float)):
        return float(response)
    if isinstance(response, list) and response:
        return _parse_commet_score(response[0])
    if not isinstance(response, dict):
        raise ValueError(f"Unsupported COMET response type: {type(response)}")

    for key in ("score", "comet_score", "commet_score"):
        if key in response:
            return float(response[key])

    data = response.get("data")
    if data is not None:
        return _parse_commet_score(data)

    scores = response.get("scores")
    if scores is not None:
        return _parse_commet_score(scores)

    raise ValueError(f"Cannot find COMET score in response: {response}")


def _call_commet_model(
    commet_url,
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
        "src": src_text,
        "mt": tgt_text,
        "ground_truth": ground_truth,
        "data_source": data_source,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        commet_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=float(timeout)) as response:
        response_body = response.read().decode("utf-8")
    return _parse_commet_score(json.loads(response_body))


def _call_commet_with_retries(
    active_commet_url,
    src_lang,
    tgt_lang,
    src_text,
    solution_str,
    ground_truth,
    data_source,
    timeout,
    max_retries,
    retry_sleep,
    retry_backoff,
):
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            return (
                _call_commet_model(
                    commet_url=active_commet_url,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    src_text=src_text,
                    tgt_text=solution_str,
                    ground_truth=ground_truth,
                    data_source=data_source,
                    timeout=timeout,
                ),
                "",
            )
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError) as exc:
            last_error = str(exc)
            if attempt < max_retries:
                sleep_seconds = retry_sleep * (retry_backoff ** attempt)
                print(
                    "\n"
                    + "=" * 96
                    + "\n"
                    + "[BR-ID COMET2 REWARD RETRY] COMET request failed; retrying before ignore.\n"
                    + f"data_source={data_source}\n"
                    + f"commet_url={active_commet_url}\n"
                    + f"attempt={attempt + 1}/{max_retries + 1}, sleep_seconds={sleep_seconds:.2f}\n"
                    + f"commet_error={last_error}\n"
                    + "=" * 96
                    + "\n"
                )
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)
    return None, last_error


def length_reward(src_text, tgt_text):
    src_len = len(_normalize_text(src_text).split())
    tgt_len = len(_normalize_text(tgt_text).split())

    if src_len <= 0:
        return -3.0, src_len, tgt_len, None

    ratio = tgt_len / float(src_len)
    if 0.90 <= ratio <= 1.10:
        reward = 1.0
    elif 0.85 <= ratio <= 1.15:
        reward = 0.5
    elif 0.80 <= ratio <= 1.20:
        reward = 0.0
    elif 0.70 <= ratio <= 1.30:
        reward = -0.5
    elif 0.60 <= ratio <= 1.40:
        reward = -1.0
    elif 0.50 <= ratio <= 1.50:
        reward = -2.0
    else:
        reward = -3.0
    return reward, src_len, tgt_len, ratio


def _call_language_detection(
    language_detect_url,
    text,
    timeout,
    max_concurrency,
    cache_size,
    batch_size,
    batch_wait_ms,
    queue_size,
):
    batcher = _get_language_batcher(
        language_detect_url=language_detect_url,
        timeout=timeout,
        max_concurrency=max_concurrency,
        batch_size=batch_size,
        batch_wait_ms=batch_wait_ms,
        queue_size=queue_size,
        cache_size=cache_size,
    )
    return batcher.detect(text)


def _expected_language_matches(detected_code, expected_tgt_lang):
    detected_code_norm = _normalize_lang(detected_code)
    expected_norm = _normalize_lang(expected_tgt_lang)
    detected_name = LANGUAGE_CODE_TO_NAME.get(detected_code_norm, detected_code_norm)
    return _normalize_lang(detected_name) == expected_norm or detected_code_norm == expected_norm


def _call_language_reward_with_retries(
    language_detect_url,
    src_text,
    tgt_text,
    expected_src_lang,
    expected_tgt_lang,
    timeout,
    max_retries,
    retry_sleep,
    retry_backoff,
    max_concurrency,
    cache_size,
    batch_size,
    batch_wait_ms,
    queue_size,
):
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            detected_src_code = ""
            detected_src_name = ""
            source_language_match = -1.0
            language_skipped_reason = ""

            if _normalize_text(src_text) and _normalize_text(expected_src_lang):
                detected_src_code = _call_language_detection(
                    language_detect_url,
                    src_text,
                    timeout,
                    max_concurrency,
                    cache_size,
                    batch_size,
                    batch_wait_ms,
                    queue_size,
                )
                detected_src_name = LANGUAGE_CODE_TO_NAME.get(_normalize_lang(detected_src_code), detected_src_code)
                if not _expected_language_matches(detected_src_code, expected_src_lang):
                    source_language_match = 0.0
                    language_skipped_reason = (
                        "source_language_mismatch: "
                        f"detected={detected_src_code}({detected_src_name}), expected={expected_src_lang}"
                    )
                    return (
                        None,
                        "",
                        "",
                        "",
                        language_skipped_reason,
                        detected_src_code,
                        detected_src_name,
                        source_language_match,
                    )
                source_language_match = 1.0

            detected_tgt_code = _call_language_detection(
                language_detect_url,
                tgt_text,
                timeout,
                max_concurrency,
                cache_size,
                batch_size,
                batch_wait_ms,
                queue_size,
            )
            detected_tgt_name = LANGUAGE_CODE_TO_NAME.get(_normalize_lang(detected_tgt_code), detected_tgt_code)
            reward = 1.0 if _expected_language_matches(detected_tgt_code, expected_tgt_lang) else -2.0
            return (
                reward,
                detected_tgt_code,
                "",
                detected_tgt_name,
                language_skipped_reason,
                detected_src_code,
                detected_src_name,
                source_language_match,
            )
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError) as exc:
            last_error = str(exc)
            if attempt < max_retries:
                sleep_seconds = retry_sleep * (retry_backoff ** attempt)
                print(
                    "\n"
                    + "=" * 96
                    + "\n"
                    + "[BR-ID COMET2 REWARD RETRY] Language detection failed; retrying before ignore.\n"
                    + f"attempt={attempt + 1}/{max_retries + 1}, sleep_seconds={sleep_seconds:.2f}\n"
                    + f"language_error={last_error}\n"
                    + "=" * 96
                    + "\n"
                )
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)
    return None, "", last_error, "", "", "", "", -1.0


def _safe_int(value, default):
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_bool(value, default):
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _weighted_available_score(components):
    total_weight = 0.0
    weighted_sum = 0.0
    for value, weight in components:
        if value is None:
            continue
        total_weight += float(weight)
        weighted_sum += float(value) * float(weight)
    if total_weight <= 0:
        return 0.0, 0.0
    return weighted_sum / total_weight, total_weight


def _shape_commet_score(
    raw_score,
    raw_min,
    raw_mid,
    raw_max,
    reward_min,
    reward_mid,
    reward_max,
    negative_curve_strength,
):
    if raw_score is None:
        return None, ""

    raw_score = float(raw_score)
    raw_min = float(raw_min)
    raw_mid = float(raw_mid)
    raw_max = float(raw_max)
    reward_min = float(reward_min)
    reward_mid = float(reward_mid)
    reward_max = float(reward_max)
    negative_curve_strength = max(1e-6, float(negative_curve_strength))

    if not raw_min < raw_mid < raw_max:
        return raw_score, "raw_score_invalid_range"

    clipped_raw_score = min(max(raw_score, raw_min), raw_max)
    if clipped_raw_score <= raw_mid:
        ratio = (clipped_raw_score - raw_min) / (raw_mid - raw_min)
        log_ratio = math.log1p(negative_curve_strength * ratio) / math.log1p(negative_curve_strength)
        shaped_score = reward_min + log_ratio * (reward_mid - reward_min)
        return shaped_score, "negative_log_positive_linear"

    ratio = (clipped_raw_score - raw_mid) / (raw_max - raw_mid)
    shaped_score = reward_mid + ratio * (reward_max - reward_mid)
    return shaped_score, "negative_log_positive_linear"


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info,
    method="strict",
    format_score=0.0,
    score=1.0,
    commet_url="",
    rm_url="",
    commet_timeout=30.0,
    rm_timeout=None,
    commet_max_retries=0,
    rm_max_retries=None,
    commet_retry_sleep=1.0,
    rm_retry_sleep=None,
    commet_retry_backoff=1.5,
    rm_retry_backoff=None,
    language_detect_url=DEFAULT_LANGUAGE_DETECT_URL,
    lang_detect_url="",
    language_timeout=DEFAULT_LANGUAGE_TIMEOUT,
    lang_timeout=None,
    language_max_retries=DEFAULT_LANGUAGE_MAX_RETRIES,
    lang_max_retries=None,
    language_retry_sleep=DEFAULT_LANGUAGE_RETRY_SLEEP,
    lang_retry_sleep=None,
    language_retry_backoff=1.5,
    lang_retry_backoff=None,
    language_max_concurrency=DEFAULT_LANGUAGE_MAX_CONCURRENCY,
    language_cache_size=DEFAULT_LANGUAGE_CACHE_SIZE,
    language_batch_size=DEFAULT_LANGUAGE_BATCH_SIZE,
    language_batch_wait_ms=DEFAULT_LANGUAGE_BATCH_WAIT_MS,
    language_queue_size=DEFAULT_LANGUAGE_QUEUE_SIZE,
    short_text_max_src_len=DEFAULT_SHORT_TEXT_MAX_SRC_LEN,
    short_text_max_extra_tokens=DEFAULT_SHORT_TEXT_MAX_EXTRA_TOKENS,
    short_text_length_penalty=DEFAULT_SHORT_TEXT_LENGTH_PENALTY,
    disable_language_reward_for_short_text=DEFAULT_DISABLE_LANGUAGE_REWARD_FOR_SHORT_TEXT,
    commet_raw_min=DEFAULT_COMMET_RAW_MIN,
    commet_raw_mid=DEFAULT_COMMET_RAW_MID,
    commet_raw_max=DEFAULT_COMMET_RAW_MAX,
    commet_reward_min=DEFAULT_COMMET_REWARD_MIN,
    commet_reward_mid=DEFAULT_COMMET_REWARD_MID,
    commet_reward_max=DEFAULT_COMMET_REWARD_MAX,
    commet_negative_curve_strength=DEFAULT_COMMET_NEGATIVE_CURVE_STRENGTH,
    empty_target_commet_raw_score=DEFAULT_EMPTY_TARGET_COMMET_RAW_SCORE,
    bleu_weight=0.25,
    commet_weight=0.25,
    length_weight=0.25,
    language_weight=0.25,
    **kwargs,
):
    extra_info = dict(extra_info or {})
    solution_str = str(solution_str or "")
    ground_truth = str(ground_truth or "")

    active_commet_url = commet_url or rm_url
    active_commet_timeout = commet_timeout if rm_timeout is None else rm_timeout
    active_commet_max_retries = commet_max_retries if rm_max_retries is None else rm_max_retries
    active_commet_retry_sleep = commet_retry_sleep if rm_retry_sleep is None else rm_retry_sleep
    active_commet_retry_backoff = commet_retry_backoff if rm_retry_backoff is None else rm_retry_backoff
    active_commet_max_retries = _safe_int(active_commet_max_retries, 0)
    active_commet_retry_sleep = max(0.0, _safe_float(active_commet_retry_sleep, 1.0))
    active_commet_retry_backoff = max(1.0, _safe_float(active_commet_retry_backoff, 1.5))

    active_language_url = lang_detect_url or language_detect_url
    active_language_timeout = language_timeout if lang_timeout is None else lang_timeout
    active_language_max_retries = language_max_retries if lang_max_retries is None else lang_max_retries
    active_language_retry_sleep = language_retry_sleep if lang_retry_sleep is None else lang_retry_sleep
    active_language_retry_backoff = language_retry_backoff if lang_retry_backoff is None else lang_retry_backoff
    active_language_max_retries = _safe_int(active_language_max_retries, 0)
    active_language_retry_sleep = max(0.0, _safe_float(active_language_retry_sleep, DEFAULT_LANGUAGE_RETRY_SLEEP))
    active_language_retry_backoff = max(1.0, _safe_float(active_language_retry_backoff, 1.5))
    active_language_max_concurrency = _safe_int(language_max_concurrency, DEFAULT_LANGUAGE_MAX_CONCURRENCY)
    active_language_max_concurrency = max(1, active_language_max_concurrency)
    active_language_cache_size = _safe_int(language_cache_size, DEFAULT_LANGUAGE_CACHE_SIZE)
    active_language_batch_size = _safe_int(language_batch_size, DEFAULT_LANGUAGE_BATCH_SIZE)
    active_language_batch_size = max(1, active_language_batch_size)
    active_language_batch_wait_ms = max(0.0, _safe_float(language_batch_wait_ms, DEFAULT_LANGUAGE_BATCH_WAIT_MS))
    active_language_queue_size = _safe_int(language_queue_size, DEFAULT_LANGUAGE_QUEUE_SIZE)
    active_language_queue_size = max(active_language_batch_size, active_language_queue_size)
    active_short_text_max_src_len = _safe_int(short_text_max_src_len, DEFAULT_SHORT_TEXT_MAX_SRC_LEN)
    active_short_text_max_extra_tokens = _safe_int(
        short_text_max_extra_tokens,
        DEFAULT_SHORT_TEXT_MAX_EXTRA_TOKENS,
    )
    active_short_text_length_penalty = _safe_float(
        short_text_length_penalty,
        DEFAULT_SHORT_TEXT_LENGTH_PENALTY,
    )
    active_disable_language_reward_for_short_text = _safe_bool(
        disable_language_reward_for_short_text,
        DEFAULT_DISABLE_LANGUAGE_REWARD_FOR_SHORT_TEXT,
    )
    active_commet_raw_min = _safe_float(commet_raw_min, DEFAULT_COMMET_RAW_MIN)
    active_commet_raw_mid = _safe_float(commet_raw_mid, DEFAULT_COMMET_RAW_MID)
    active_commet_raw_max = _safe_float(commet_raw_max, DEFAULT_COMMET_RAW_MAX)
    active_commet_reward_min = _safe_float(commet_reward_min, DEFAULT_COMMET_REWARD_MIN)
    active_commet_reward_mid = _safe_float(commet_reward_mid, DEFAULT_COMMET_REWARD_MID)
    active_commet_reward_max = _safe_float(commet_reward_max, DEFAULT_COMMET_REWARD_MAX)
    active_commet_negative_curve_strength = _safe_float(
        commet_negative_curve_strength,
        DEFAULT_COMMET_NEGATIVE_CURVE_STRENGTH,
    )
    active_empty_target_commet_raw_score = _safe_float(
        empty_target_commet_raw_score,
        DEFAULT_EMPTY_TARGET_COMMET_RAW_SCORE,
    )

    bleu_score = bleu_reward(solution_str, ground_truth)

    src_lang = ""
    tgt_lang = ""
    src_text = ""
    field_error = ""
    try:
        src_lang, tgt_lang, src_text = _extract_commet_fields(extra_info)
    except ValueError as exc:
        field_error = str(exc)
        tgt_lang = str(_first_non_empty(extra_info, ("tgt_lang",), ""))
    expected_src_lang = str(_first_non_empty(extra_info, ("lang_type", "source_lang_type", "src_lang"), src_lang))

    raw_len_score, src_len, tgt_len, length_ratio = length_reward(src_text, solution_str)
    is_short_text = 0 < src_len <= active_short_text_max_src_len
    len_score = raw_len_score if is_short_text else None
    short_text_length_penalty_applied = False
    if is_short_text and tgt_len > src_len + active_short_text_max_extra_tokens:
        len_score = active_short_text_length_penalty
        short_text_length_penalty_applied = True

    commet_raw_score = None
    commet_score = None
    commet_score_mode = ""
    commet_error = ""
    empty_target_commet_default_applied = False
    language_score = None
    language_error = ""
    language_skipped_reason = ""
    detected_language = ""
    detected_language_name = ""
    detected_src_language = ""
    detected_src_language_name = ""
    source_language_match = -1.0

    if active_commet_url and src_text and not solution_str.strip():
        commet_raw_score = active_empty_target_commet_raw_score
        commet_score, shaped_mode = _shape_commet_score(
            raw_score=commet_raw_score,
            raw_min=active_commet_raw_min,
            raw_mid=active_commet_raw_mid,
            raw_max=active_commet_raw_max,
            reward_min=active_commet_reward_min,
            reward_mid=active_commet_reward_mid,
            reward_max=active_commet_reward_max,
            negative_curve_strength=active_commet_negative_curve_strength,
        )
        commet_score_mode = f"empty_target_default_{shaped_mode}"
        empty_target_commet_default_applied = True

    with ThreadPoolExecutor(max_workers=2) as executor:
        commet_future = None
        language_future = None

        if active_commet_url and src_text and solution_str.strip():
            commet_future = executor.submit(
                _call_commet_with_retries,
                active_commet_url,
                src_lang,
                tgt_lang,
                src_text,
                solution_str,
                ground_truth,
                data_source,
                active_commet_timeout,
                active_commet_max_retries,
                active_commet_retry_sleep,
                active_commet_retry_backoff,
            )

        if active_disable_language_reward_for_short_text and is_short_text:
            language_skipped_reason = (
                f"short_text_src_len={src_len} <= short_text_max_src_len={active_short_text_max_src_len}"
            )
        elif active_language_url and solution_str.strip() and tgt_lang:
            language_future = executor.submit(
                _call_language_reward_with_retries,
                active_language_url,
                src_text,
                solution_str,
                expected_src_lang,
                tgt_lang,
                active_language_timeout,
                active_language_max_retries,
                active_language_retry_sleep,
                active_language_retry_backoff,
                active_language_max_concurrency,
                active_language_cache_size,
                active_language_batch_size,
                active_language_batch_wait_ms,
                active_language_queue_size,
            )

        if commet_future is not None:
            try:
                commet_raw_score, commet_error = commet_future.result()
                commet_score, commet_score_mode = _shape_commet_score(
                    raw_score=commet_raw_score,
                    raw_min=active_commet_raw_min,
                    raw_mid=active_commet_raw_mid,
                    raw_max=active_commet_raw_max,
                    reward_min=active_commet_reward_min,
                    reward_mid=active_commet_reward_mid,
                    reward_max=active_commet_reward_max,
                    negative_curve_strength=active_commet_negative_curve_strength,
                )
            except Exception as exc:
                commet_error = str(exc)

        if language_future is not None:
            try:
                (
                    language_score,
                    detected_language,
                    language_error,
                    detected_language_name,
                    language_skipped_reason_from_future,
                    detected_src_language,
                    detected_src_language_name,
                    source_language_match,
                ) = language_future.result()
                if language_skipped_reason_from_future:
                    language_skipped_reason = language_skipped_reason_from_future
            except Exception as exc:
                language_error = str(exc)

    if commet_raw_score is None and active_commet_url:
        print(
            "\n"
            + "=" * 96
            + "\n"
            + "[BR-ID COMET2 REWARD WARNING] COMET score is unavailable; ignore COMET component.\n"
            + f"data_source={data_source}\n"
            + f"commet_url={active_commet_url}\n"
            + f"commet_error={commet_error or field_error or 'COMET model did not return an available score'}\n"
            + "=" * 96
            + "\n"
        )

    if language_score is None and active_language_url and not language_skipped_reason:
        print(
            "\n"
            + "=" * 96
            + "\n"
            + "[BR-ID COMET2 REWARD WARNING] Language reward is unavailable; ignore language component.\n"
            + f"data_source={data_source}\n"
            + f"language_detect_url={active_language_url}\n"
            + f"expected_src_lang={expected_src_lang}\n"
            + f"expected_tgt_lang={tgt_lang}\n"
            + f"language_error={language_error or field_error or 'language detection did not return an available result'}\n"
            + "=" * 96
            + "\n"
        )

    final_score, active_weight = _weighted_available_score(
        (
            (bleu_score, bleu_weight),
            (commet_score, commet_weight),
            (len_score, length_weight),
            (language_score, language_weight),
        )
    )

    return {
        "score": float(final_score),
        "quality_score": float(final_score),
        "bleu_score": float(bleu_score) if bleu_score is not None else -1.0,
        "bleu_available": 1.0 if bleu_score is not None else 0.0,
        "commet_raw_score": float(commet_raw_score) if commet_raw_score is not None else -1.0,
        "commet_score": float(commet_score) if commet_score is not None else -1.0,
        "commet_score_mode": commet_score_mode,
        "commet_raw_min": float(active_commet_raw_min),
        "commet_raw_mid": float(active_commet_raw_mid),
        "commet_raw_max": float(active_commet_raw_max),
        "commet_reward_min": float(active_commet_reward_min),
        "commet_reward_mid": float(active_commet_reward_mid),
        "commet_reward_max": float(active_commet_reward_max),
        "commet_negative_curve_strength": float(active_commet_negative_curve_strength),
        "empty_target_commet_raw_score": float(active_empty_target_commet_raw_score),
        "empty_target_commet_default_applied": 1.0 if empty_target_commet_default_applied else 0.0,
        "commet_available": 1.0 if commet_score is not None else 0.0,
        "length_score": float(len_score) if len_score is not None else -1.0,
        "length_available": 1.0 if len_score is not None else 0.0,
        "raw_length_score": float(raw_len_score),
        "src_len": float(src_len),
        "tgt_len": float(tgt_len),
        "length_ratio": float(length_ratio) if length_ratio is not None else -1.0,
        "short_text": 1.0 if is_short_text else 0.0,
        "short_text_length_penalty_applied": 1.0 if short_text_length_penalty_applied else 0.0,
        "language_score": float(language_score) if language_score is not None else -1.0,
        "language_available": 1.0 if language_score is not None else 0.0,
        "language_skipped_reason": language_skipped_reason,
        "detected_language": detected_language,
        "detected_language_name": detected_language_name,
        "detected_src_language": detected_src_language,
        "detected_src_language_name": detected_src_language_name,
        "expected_src_lang": expected_src_lang,
        "source_language_match": float(source_language_match),
        "expected_tgt_lang": tgt_lang,
        "active_reward_weight": float(active_weight),
        "bad_penalty": 0.0,
        "commet_error": commet_error,
        "language_error": language_error,
        "field_error": field_error,
    }

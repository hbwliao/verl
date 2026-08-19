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
import os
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
    "zh": "Chinese (Simplified)",
    "zh_cn": "Chinese (Simplified)",
    "zh-cn": "Chinese (Simplified)",
    "zh_hans": "Chinese (Simplified)",
    "zh-hans": "Chinese (Simplified)",
    "zh_tw": "Chinese (Traditional)",
    "zh-tw": "Chinese (Traditional)",
    "zh_hant": "Chinese (Traditional)",
    "zh-hant": "Chinese (Traditional)",
    "my": "Burmese",
    "mm": "Burmese",
    "es": "Spanish",
    "km": "Khmer",
    "th": "Thai",
    "vi": "Vietnamese",
}

EXPECTED_LANGUAGE_TO_CODES = {
    "brazilian portuguese": {"pt"},
    "brazilianportuguese": {"pt"},
    "burmese": {"my", "mm"},
    "chinese (simplified)": {"zh", "zh_cn", "zh-cn", "zh_hans", "zh-hans"},
    "chinesesimplified": {"zh", "zh_cn", "zh-cn", "zh_hans", "zh-hans"},
    "chinese (traditional)": {"zh_tw", "zh-tw", "zh_hant", "zh-hant"},
    "chinesetraditional": {"zh_tw", "zh-tw", "zh_hant", "zh-hant"},
    "english": {"en"},
    "indonesian": {"id", "ms"},
    # The current detector often returns id for Malay text; accept both to
    # avoid penalizing correct Malay outputs because of detector granularity.
    "malay": {"ms", "id"},
    "spanish": {"es"},
    "khmer": {"km"},
    "thai": {"th"},
    "vietnamese": {"vi"},
}

CHAR_LENGTH_LANGUAGES = {
    "chinese (simplified)",
    "chinesesimplified",
    "chinese (traditional)",
    "chinesetraditional",
    "japanese",
    "ja",
    "thai",
    "th",
    "khmer",
    "km",
    "burmese",
    "my",
    "mm",
}

WORD_LENGTH_LANGUAGES = {
    "english",
    "en",
    "brazilian portuguese",
    "brazilianportuguese",
    "portuguese",
    "pt",
    "spanish",
    "es",
    "indonesian",
    "id",
    "malay",
    "ms",
    "vietnamese",
    "vi",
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
DEFAULT_ENABLE_NO_REFERENCE_LENGTH_REWARD = False
DEFAULT_SOURCE_LENGTH_REWARD = False
DEFAULT_SOURCE_LENGTH_TOKENIZER_PATH = os.environ.get("SOURCE_LENGTH_TOKENIZER_PATH", "")
DEFAULT_SOURCE_LENGTH_GOOD_MIN_RATIO = 1.40
DEFAULT_SOURCE_LENGTH_GOOD_MAX_RATIO = 6.00
DEFAULT_SOURCE_LENGTH_SOFT_MIN_RATIO = 0.90
DEFAULT_SOURCE_LENGTH_SOFT_MAX_RATIO = 8.00
DEFAULT_SOURCE_LENGTH_HARD_MIN_RATIO = 0.50
DEFAULT_SOURCE_LENGTH_HARD_MAX_RATIO = 10.00
DEFAULT_COMMET_RAW_MIN = 0.0
DEFAULT_COMMET_RAW_MID = 0.5
DEFAULT_COMMET_RAW_MAX = 1.0
DEFAULT_COMMET_REWARD_MIN = -5.0
DEFAULT_COMMET_REWARD_MID = 0.0
DEFAULT_COMMET_REWARD_MAX = 2.0
DEFAULT_COMMET_NEGATIVE_CURVE_STRENGTH = 9.0
DEFAULT_COMMET_SCORE_TRANSFORM = "raw"
DEFAULT_EMPTY_TARGET_COMMET_RAW_SCORE = 0.1
DEFAULT_BLEU_TOKENIZER_MODE = "auto"
DEFAULT_SPBLEU_MODEL_PATH = (
    os.environ.get("SPBLEU_MODEL_PATH")
    or os.environ.get("FLORES_SPBLEU_MODEL_PATH")
    or ""
)
DEFAULT_MUST_GT_INPUT_PATH = os.path.join(
    os.path.dirname(__file__),
    "must_gt_input_data",
    "br-id-pt.txt",
)
DEFAULT_MUST_GT_REWARD_BONUS = 3.0

_LANGUAGE_CACHE = OrderedDict()
_LANGUAGE_CACHE_LOCK = threading.Lock()
_LANGUAGE_BATCHERS = {}
_LANGUAGE_BATCHERS_LOCK = threading.Lock()
_MUST_GT_INPUT_CACHE = {}
_MUST_GT_INPUT_CACHE_LOCK = threading.Lock()
_SPBLEU_PROCESSOR_CACHE = {}
_SPBLEU_PROCESSOR_CACHE_LOCK = threading.Lock()
_SOURCE_LENGTH_TOKENIZER_CACHE = {}
_SOURCE_LENGTH_TOKENIZER_CACHE_LOCK = threading.Lock()
_SACREBLEU_SPBLEU_METRIC = None
_SACREBLEU_SPBLEU_UNAVAILABLE = False

NO_SPACE_BLEU_LANGUAGES = set(CHAR_LENGTH_LANGUAGES)


def _env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _reward_verbose_log():
    return _env_bool("REWARD_VERBOSE_LOG", False)


def _normalize_text(value):
    return str(value or "").strip()


def _normalize_match_text(value):
    return " ".join(str(value or "").strip().split())


def _short_log_text(value, max_chars=160):
    text = _normalize_match_text(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...(truncated)"


def _normalize_lang(value):
    return " ".join(str(value or "").strip().lower().split())


def _get_source_length_tokenizer(tokenizer_path):
    tokenizer_path = _normalize_text(tokenizer_path or DEFAULT_SOURCE_LENGTH_TOKENIZER_PATH)
    if not tokenizer_path:
        return None

    cache_key = os.path.abspath(os.path.expanduser(tokenizer_path))
    with _SOURCE_LENGTH_TOKENIZER_CACHE_LOCK:
        cached = _SOURCE_LENGTH_TOKENIZER_CACHE.get(cache_key)
        if cached is not None:
            return cached

    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            local_files_only=True,
            use_fast=True,
        )
    except Exception as exc:
        if _reward_verbose_log():
            print(
                "[SourceLengthReward] tokenizer load failed; fallback to non-space char length. "
                f"path={tokenizer_path} error={type(exc).__name__}: {exc}",
                flush=True,
            )
        tokenizer = None

    with _SOURCE_LENGTH_TOKENIZER_CACHE_LOCK:
        _SOURCE_LENGTH_TOKENIZER_CACHE[cache_key] = tokenizer
    return tokenizer


def _model_token_length(text, tokenizer):
    if tokenizer is None:
        return None
    text = _normalize_text(text)
    if not text:
        return 0
    encoded = tokenizer(text, add_special_tokens=False)
    input_ids = encoded.get("input_ids") if hasattr(encoded, "get") else None
    if input_ids is None:
        return None
    return len(input_ids)


def _load_must_gt_inputs(path):
    path = str(path or "")
    if not path:
        return set()

    try:
        stat = os.stat(path)
        cache_key = (path, stat.st_mtime_ns, stat.st_size)
    except OSError:
        cache_key = (path, None, None)

    with _MUST_GT_INPUT_CACHE_LOCK:
        cached = _MUST_GT_INPUT_CACHE.get(cache_key)
        if cached is not None:
            return cached

    must_inputs = set()
    try:
        with open(path, encoding="utf-8") as file:
            for line in file:
                normalized_line = _normalize_match_text(line)
                if normalized_line:
                    must_inputs.add(normalized_line)
    except OSError as exc:
        if _reward_verbose_log():
            print(f"[BR-ID COMET3 REWARD WARNING] Cannot read must_gt_input_path={path}: {exc}")

    with _MUST_GT_INPUT_CACHE_LOCK:
        _MUST_GT_INPUT_CACHE.clear()
        _MUST_GT_INPUT_CACHE[cache_key] = must_inputs
    return must_inputs


def _is_must_gt_input(src_text, must_gt_input_path):
    normalized_src_text = _normalize_match_text(src_text)
    if not normalized_src_text:
        return False
    return normalized_src_text in _load_must_gt_inputs(must_gt_input_path)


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


def _contains_no_space_script(text):
    for char in str(text or ""):
        code = ord(char)
        if (
            0x1780 <= code <= 0x17FF  # Khmer
            or 0x0E00 <= code <= 0x0E7F  # Thai
            or 0x1000 <= code <= 0x109F  # Myanmar
            or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
            or 0x3400 <= code <= 0x4DBF  # CJK Extension A
            or 0x3040 <= code <= 0x30FF  # Hiragana/Katakana
            or 0xAC00 <= code <= 0xD7AF  # Hangul
            or 0x0E80 <= code <= 0x0EFF  # Lao
        ):
            return True
    return False


def _should_use_spbleu(target_lang, pred, answer):
    normalized_lang = _normalize_lang(target_lang)
    if normalized_lang in NO_SPACE_BLEU_LANGUAGES:
        return True
    # Some datasets use incomplete language labels. Fall back to script
    # detection for languages where whitespace tokenization is unreliable.
    return _contains_no_space_script(pred) or _contains_no_space_script(answer)


def _load_spbleu_processor(spbleu_model_path):
    path = str(spbleu_model_path or "").strip()
    if not path:
        return None

    with _SPBLEU_PROCESSOR_CACHE_LOCK:
        cached = _SPBLEU_PROCESSOR_CACHE.get(path)
        if cached is not None:
            return cached

    try:
        import sentencepiece as spm

        processor = spm.SentencePieceProcessor()
        processor.Load(path)
    except Exception as exc:
        if _reward_verbose_log():
            print(f"[BR-ID COMET3 REWARD WARNING] Cannot load spBLEU sentencepiece model={path}: {exc}")
        processor = None

    with _SPBLEU_PROCESSOR_CACHE_LOCK:
        _SPBLEU_PROCESSOR_CACHE[path] = processor
    return processor


def _sacrebleu_spbleu_reward(pred, answer):
    global _SACREBLEU_SPBLEU_METRIC, _SACREBLEU_SPBLEU_UNAVAILABLE

    if _SACREBLEU_SPBLEU_UNAVAILABLE:
        return None

    try:
        if _SACREBLEU_SPBLEU_METRIC is None:
            from sacrebleu.metrics import BLEU

            try:
                _SACREBLEU_SPBLEU_METRIC = BLEU(tokenize="spm", smooth_method="exp", effective_order=True)
            except TypeError:
                _SACREBLEU_SPBLEU_METRIC = BLEU(tokenize="spm", smooth_method="exp")
        score = _SACREBLEU_SPBLEU_METRIC.sentence_score(pred, [answer]).score
        return float(score) / 100.0
    except Exception as exc:
        _SACREBLEU_SPBLEU_UNAVAILABLE = True
        if _reward_verbose_log():
            print(f"[BR-ID COMET3 REWARD WARNING] sacrebleu spBLEU unavailable: {exc}")
        return None


def _tokenize_for_bleu(text, tokenizer_mode, spbleu_model_path=""):
    text = _normalize_text(text)
    if tokenizer_mode == "spbleu":
        processor = _load_spbleu_processor(spbleu_model_path)
        if processor is not None:
            return list(processor.EncodeAsPieces(text)), "spbleu"
        return [char for char in text if not char.isspace()], "char_bleu_fallback"
    return text.split(), "word_bleu"


def bleu_reward(
    pred,
    answer,
    target_lang="",
    tokenizer_mode=DEFAULT_BLEU_TOKENIZER_MODE,
    spbleu_model_path=DEFAULT_SPBLEU_MODEL_PATH,
    return_meta=False,
):
    pred = _normalize_text(pred)
    answer = _normalize_text(answer)

    if not pred or not answer:
        if return_meta:
            return None, "unavailable"
        return None

    try:
        mode = str(tokenizer_mode or DEFAULT_BLEU_TOKENIZER_MODE).strip().lower()
        if mode in {"auto", ""}:
            mode = "spbleu" if _should_use_spbleu(target_lang, pred, answer) else "word"
        elif mode in {"spm", "sentencepiece", "sentence_piece"}:
            mode = "spbleu"
        elif mode in {"space", "whitespace", "word_bleu"}:
            mode = "word"

        if _normalize_match_text(pred) == _normalize_match_text(answer):
            actual_tokenizer = "spbleu_exact_match" if mode == "spbleu" else "word_bleu_exact_match"
            if return_meta:
                return 1.0, actual_tokenizer
            return 1.0

        if mode == "spbleu" and not str(spbleu_model_path or "").strip():
            sacrebleu_value = _sacrebleu_spbleu_reward(pred, answer)
            if sacrebleu_value is not None:
                if return_meta:
                    return sacrebleu_value, "spbleu_sacrebleu"
                return sacrebleu_value

        cand_tokens, actual_tokenizer = _tokenize_for_bleu(pred, mode, spbleu_model_path)
        answer_tokens, answer_tokenizer = _tokenize_for_bleu(answer, mode, spbleu_model_path)
        if actual_tokenizer != answer_tokenizer:
            actual_tokenizer = f"{actual_tokenizer}/{answer_tokenizer}"
        if not cand_tokens or not answer_tokens:
            if return_meta:
                return None, actual_tokenizer
            return None

        ref_tokens = [answer_tokens]
        smooth_fn = SmoothingFunction().method4
        value = float(
            sentence_bleu(
                ref_tokens,
                cand_tokens,
                weights=(0.25, 0.25, 0.25, 0.25),
                smoothing_function=smooth_fn,
            )
        )
        if return_meta:
            return value, actual_tokenizer
        return value
    except Exception as exc:
        if _reward_verbose_log():
            print(f"BLEU compute failed: {exc}")
        if return_meta:
            return None, "error"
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
                if _reward_verbose_log():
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


def _length_count_for_language(text, target_lang):
    normalized_lang = _normalize_lang(target_lang)
    text = _normalize_text(text)
    if normalized_lang in CHAR_LENGTH_LANGUAGES:
        return sum(1 for char in text if not char.isspace()), "char"
    if normalized_lang in WORD_LENGTH_LANGUAGES:
        return len(text.split()), "word"

    token_count = len(text.split())
    if token_count > 1:
        return token_count, "word_fallback"
    return sum(1 for char in text if not char.isspace()), "char_fallback"


def reference_length_reward(reference_text, candidate_text, target_lang):
    ref_len, metric = _length_count_for_language(reference_text, target_lang)
    cand_len, _ = _length_count_for_language(candidate_text, target_lang)

    if ref_len <= 0:
        return None, ref_len, cand_len, None, metric

    ratio = cand_len / float(ref_len)
    if 0.60 <= ratio <= 2.00:
        reward = 0.0
    elif 0.45 <= ratio < 0.60 or 2.00 < ratio <= 3.00:
        reward = -0.2
    else:
        reward = -0.6
    return reward, ref_len, cand_len, ratio, metric


def source_length_reward_fn(
    source_text,
    candidate_text,
    tokenizer_path=DEFAULT_SOURCE_LENGTH_TOKENIZER_PATH,
    good_min_ratio=DEFAULT_SOURCE_LENGTH_GOOD_MIN_RATIO,
    good_max_ratio=DEFAULT_SOURCE_LENGTH_GOOD_MAX_RATIO,
    soft_min_ratio=DEFAULT_SOURCE_LENGTH_SOFT_MIN_RATIO,
    soft_max_ratio=DEFAULT_SOURCE_LENGTH_SOFT_MAX_RATIO,
    hard_min_ratio=DEFAULT_SOURCE_LENGTH_HARD_MIN_RATIO,
    hard_max_ratio=DEFAULT_SOURCE_LENGTH_HARD_MAX_RATIO,
):
    """No-reference source/candidate length constraint for vi->km.

    Prefer the training model tokenizer so Vietnamese source and Khmer output
    are measured in the same unit used by rollout/training. If the tokenizer is
    unavailable on a worker, fall back to non-space character counts rather
    than failing reward computation.
    """
    tokenizer = _get_source_length_tokenizer(tokenizer_path)
    src_token_len = _model_token_length(source_text, tokenizer)
    tgt_token_len = _model_token_length(candidate_text, tokenizer)
    if src_token_len is not None and tgt_token_len is not None:
        src_len = src_token_len
        tgt_len = tgt_token_len
        metric = "model_token"
    else:
        src_len = sum(1 for char in _normalize_text(source_text) if not char.isspace())
        tgt_len = sum(1 for char in _normalize_text(candidate_text) if not char.isspace())
        metric = "source_char_fallback"

    if src_len <= 0:
        return None, src_len, tgt_len, None, metric
    if tgt_len <= 0:
        return -3.0, src_len, tgt_len, 0.0, metric

    good_min = _safe_float(good_min_ratio, DEFAULT_SOURCE_LENGTH_GOOD_MIN_RATIO)
    good_max = _safe_float(good_max_ratio, DEFAULT_SOURCE_LENGTH_GOOD_MAX_RATIO)
    soft_min = _safe_float(soft_min_ratio, DEFAULT_SOURCE_LENGTH_SOFT_MIN_RATIO)
    soft_max = _safe_float(soft_max_ratio, DEFAULT_SOURCE_LENGTH_SOFT_MAX_RATIO)
    hard_min = _safe_float(hard_min_ratio, DEFAULT_SOURCE_LENGTH_HARD_MIN_RATIO)
    hard_max = _safe_float(hard_max_ratio, DEFAULT_SOURCE_LENGTH_HARD_MAX_RATIO)

    ratio = tgt_len / float(src_len)
    if good_min <= ratio <= good_max:
        reward = 1.0
    elif soft_min <= ratio < good_min or good_max < ratio <= soft_max:
        reward = 0.0
    elif hard_min <= ratio < soft_min or soft_max < ratio <= hard_max:
        reward = -1.0
    else:
        reward = -3.0
    return reward, src_len, tgt_len, ratio, metric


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
    expected_codes = EXPECTED_LANGUAGE_TO_CODES.get(expected_norm)
    if expected_codes and detected_code_norm in expected_codes:
        return True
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
            language_skipped_reason = "source_language_detection_skipped"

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
                if _reward_verbose_log():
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


def _build_commet_reward_score(
    raw_score,
    score_transform,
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

    transform = str(score_transform or DEFAULT_COMMET_SCORE_TRANSFORM).strip().lower()
    if transform in {"raw", "origin", "original", "none", "identity"}:
        return float(raw_score), "raw"
    if transform in {"shaped", "shape", "mapped", "mapping", "reward", "-5_to_2", "minus5_to_2"}:
        return _shape_commet_score(
            raw_score=raw_score,
            raw_min=raw_min,
            raw_mid=raw_mid,
            raw_max=raw_max,
            reward_min=reward_min,
            reward_mid=reward_mid,
            reward_max=reward_max,
            negative_curve_strength=negative_curve_strength,
        )
    return float(raw_score), f"raw_unknown_transform_{transform}"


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
    enable_no_reference_length_reward=DEFAULT_ENABLE_NO_REFERENCE_LENGTH_REWARD,
    source_length_reward=DEFAULT_SOURCE_LENGTH_REWARD,
    source_length_tokenizer_path=DEFAULT_SOURCE_LENGTH_TOKENIZER_PATH,
    source_length_good_min_ratio=DEFAULT_SOURCE_LENGTH_GOOD_MIN_RATIO,
    source_length_good_max_ratio=DEFAULT_SOURCE_LENGTH_GOOD_MAX_RATIO,
    source_length_soft_min_ratio=DEFAULT_SOURCE_LENGTH_SOFT_MIN_RATIO,
    source_length_soft_max_ratio=DEFAULT_SOURCE_LENGTH_SOFT_MAX_RATIO,
    source_length_hard_min_ratio=DEFAULT_SOURCE_LENGTH_HARD_MIN_RATIO,
    source_length_hard_max_ratio=DEFAULT_SOURCE_LENGTH_HARD_MAX_RATIO,
    commet_raw_min=DEFAULT_COMMET_RAW_MIN,
    commet_raw_mid=DEFAULT_COMMET_RAW_MID,
    commet_raw_max=DEFAULT_COMMET_RAW_MAX,
    commet_reward_min=DEFAULT_COMMET_REWARD_MIN,
    commet_reward_mid=DEFAULT_COMMET_REWARD_MID,
    commet_reward_max=DEFAULT_COMMET_REWARD_MAX,
    commet_negative_curve_strength=DEFAULT_COMMET_NEGATIVE_CURVE_STRENGTH,
    commet_score_transform=DEFAULT_COMMET_SCORE_TRANSFORM,
    empty_target_commet_raw_score=DEFAULT_EMPTY_TARGET_COMMET_RAW_SCORE,
    bleu_tokenizer_mode=DEFAULT_BLEU_TOKENIZER_MODE,
    spbleu_model_path=DEFAULT_SPBLEU_MODEL_PATH,
    must_gt_input_path=DEFAULT_MUST_GT_INPUT_PATH,
    must_gt_reward_bonus=DEFAULT_MUST_GT_REWARD_BONUS,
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

    language_reward_enabled = _safe_bool(
        kwargs.get("language_reward", kwargs.get("language_reward_enabled", language_weight > 0.0)),
        language_weight > 0.0,
    )
    active_language_url = (lang_detect_url or language_detect_url) if language_reward_enabled and language_weight > 0.0 else ""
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
    active_enable_no_reference_length_reward = _safe_bool(
        enable_no_reference_length_reward,
        DEFAULT_ENABLE_NO_REFERENCE_LENGTH_REWARD,
    )
    active_source_length_reward = _safe_bool(source_length_reward, DEFAULT_SOURCE_LENGTH_REWARD)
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
    active_commet_score_transform = str(commet_score_transform or DEFAULT_COMMET_SCORE_TRANSFORM).strip().lower()
    active_empty_target_commet_raw_score = _safe_float(
        empty_target_commet_raw_score,
        DEFAULT_EMPTY_TARGET_COMMET_RAW_SCORE,
    )
    active_must_gt_reward_bonus = _safe_float(must_gt_reward_bonus, DEFAULT_MUST_GT_REWARD_BONUS)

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
    must_gt_input_matched = _is_must_gt_input(src_text, must_gt_input_path)
    bleu_score, bleu_tokenizer = bleu_reward(
        solution_str,
        ground_truth,
        target_lang=tgt_lang,
        tokenizer_mode=bleu_tokenizer_mode,
        spbleu_model_path=spbleu_model_path,
        return_meta=True,
    )

    default_raw_len_score, src_len, default_tgt_len, default_length_ratio = length_reward(src_text, solution_str)
    is_short_text = 0 < src_len <= active_short_text_max_src_len
    raw_len_score = default_raw_len_score
    tgt_len = default_tgt_len
    length_ratio = default_length_ratio
    len_score = raw_len_score if active_enable_no_reference_length_reward and is_short_text else None
    length_reference_len = 0
    length_metric = "word_default"
    length_compare_target = "source" if active_enable_no_reference_length_reward and is_short_text else "none"
    length_reward_min = -3.0
    length_reward_max = 1.0
    short_text_length_penalty_applied = False
    source_length_reward_applied = False

    if _normalize_text(ground_truth):
        (
            reference_len_score,
            length_reference_len,
            reference_tgt_len,
            reference_length_ratio,
            reference_length_metric,
        ) = reference_length_reward(ground_truth, solution_str, tgt_lang)
        if reference_len_score is not None:
            raw_len_score = reference_len_score
            len_score = reference_len_score
            tgt_len = reference_tgt_len
            length_ratio = reference_length_ratio
            length_metric = reference_length_metric
            length_compare_target = "reference"
            length_reward_min = -0.6
            length_reward_max = 0.0
    elif active_source_length_reward:
        (
            source_len_score,
            source_len_chars,
            source_tgt_chars,
            source_length_ratio,
            source_length_metric,
        ) = source_length_reward_fn(
            src_text,
            solution_str,
            tokenizer_path=source_length_tokenizer_path,
            good_min_ratio=source_length_good_min_ratio,
            good_max_ratio=source_length_good_max_ratio,
            soft_min_ratio=source_length_soft_min_ratio,
            soft_max_ratio=source_length_soft_max_ratio,
            hard_min_ratio=source_length_hard_min_ratio,
            hard_max_ratio=source_length_hard_max_ratio,
        )
        if source_len_score is not None:
            raw_len_score = source_len_score
            len_score = source_len_score
            src_len = source_len_chars
            tgt_len = source_tgt_chars
            length_ratio = source_length_ratio
            length_metric = source_length_metric
            length_compare_target = "source_model_token" if source_length_metric == "model_token" else "source_char"
            source_length_reward_applied = True
    elif (
        active_enable_no_reference_length_reward
        and is_short_text
        and tgt_len > src_len + active_short_text_max_extra_tokens
    ):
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
        commet_score, shaped_mode = _build_commet_reward_score(
            raw_score=commet_raw_score,
            score_transform=active_commet_score_transform,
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
                commet_score, commet_score_mode = _build_commet_reward_score(
                    raw_score=commet_raw_score,
                    score_transform=active_commet_score_transform,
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

    if commet_raw_score is None and active_commet_url and _reward_verbose_log():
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

    if language_score is None and active_language_url and not language_skipped_reason and _reward_verbose_log():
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
    base_score = final_score
    must_gt_reference_matched = (
        must_gt_input_matched
        and bool(_normalize_match_text(ground_truth))
        and _normalize_match_text(solution_str) == _normalize_match_text(ground_truth)
    )
    if must_gt_reference_matched and _reward_verbose_log():
        print(
            "\n"
            + "=" * 96
            + "\n"
            + "[BR-ID COMET3 REWARD][Strong-Anchor] reference output matched must_gt input.\n"
            + f"data_source={data_source}\n"
            + f"base_score={float(base_score):.6f}, fixed_bonus_disabled={float(active_must_gt_reward_bonus):.6f}, "
            + f"final_score={float(final_score):.6f}\n"
            + f"active_reward_weight={float(active_weight):.6f}\n"
            + f"src_text={_short_log_text(src_text)}\n"
            + f"ground_truth={_short_log_text(ground_truth)}\n"
            + "=" * 96
            + "\n"
        )

    return {
        "score": float(final_score),
        "quality_score": float(final_score),
        "base_score": float(base_score),
        "must_gt_input_matched": 1.0 if must_gt_input_matched else 0.0,
        "must_gt_reference_matched": 1.0 if must_gt_reference_matched else 0.0,
        "must_gt_reward_bonus": 0.0,
        "must_gt_fixed_bonus_disabled": float(active_must_gt_reward_bonus if must_gt_reference_matched else 0.0),
        "must_gt_input_path": str(must_gt_input_path or ""),
        "bleu_score": float(bleu_score) if bleu_score is not None else -1.0,
        "bleu_available": 1.0 if bleu_score is not None else 0.0,
        "bleu_tokenizer": str(bleu_tokenizer),
        "bleu_tokenizer_mode": str(bleu_tokenizer_mode or DEFAULT_BLEU_TOKENIZER_MODE),
        "spbleu_model_path": str(spbleu_model_path or ""),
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
        "commet_score_transform": active_commet_score_transform,
        "empty_target_commet_raw_score": float(active_empty_target_commet_raw_score),
        "empty_target_commet_default_applied": 1.0 if empty_target_commet_default_applied else 0.0,
        "commet_available": 1.0 if commet_score is not None else 0.0,
        "commet_unavailable": 1.0 if commet_raw_score is None and active_commet_url else 0.0,
        "length_score": float(len_score) if len_score is not None else -1.0,
        "length_available": 1.0 if len_score is not None else 0.0,
        "raw_length_score": float(raw_len_score),
        "default_raw_length_score": float(default_raw_len_score),
        "src_len": float(src_len),
        "tgt_len": float(tgt_len),
        "default_tgt_len": float(default_tgt_len),
        "length_reference_len": float(length_reference_len),
        "length_ratio": float(length_ratio) if length_ratio is not None else -1.0,
        "default_length_ratio": float(default_length_ratio) if default_length_ratio is not None else -1.0,
        "length_metric": length_metric,
        "length_compare_target": length_compare_target,
        "length_reward_min": float(length_reward_min),
        "length_reward_max": float(length_reward_max),
        "short_text": 1.0 if is_short_text else 0.0,
        "no_reference_length_reward_enabled": 1.0 if active_enable_no_reference_length_reward else 0.0,
        "short_text_length_penalty_applied": 1.0 if short_text_length_penalty_applied else 0.0,
        "source_length_reward_enabled": 1.0 if active_source_length_reward else 0.0,
        "source_length_reward_applied": 1.0 if source_length_reward_applied else 0.0,
        "source_length_tokenizer_path": str(source_length_tokenizer_path or DEFAULT_SOURCE_LENGTH_TOKENIZER_PATH),
        "source_length_good_min_ratio": float(_safe_float(source_length_good_min_ratio, DEFAULT_SOURCE_LENGTH_GOOD_MIN_RATIO)),
        "source_length_good_max_ratio": float(_safe_float(source_length_good_max_ratio, DEFAULT_SOURCE_LENGTH_GOOD_MAX_RATIO)),
        "source_length_soft_min_ratio": float(_safe_float(source_length_soft_min_ratio, DEFAULT_SOURCE_LENGTH_SOFT_MIN_RATIO)),
        "source_length_soft_max_ratio": float(_safe_float(source_length_soft_max_ratio, DEFAULT_SOURCE_LENGTH_SOFT_MAX_RATIO)),
        "source_length_hard_min_ratio": float(_safe_float(source_length_hard_min_ratio, DEFAULT_SOURCE_LENGTH_HARD_MIN_RATIO)),
        "source_length_hard_max_ratio": float(_safe_float(source_length_hard_max_ratio, DEFAULT_SOURCE_LENGTH_HARD_MAX_RATIO)),
        "language_score": float(language_score) if language_score is not None else -1.0,
        "language_available": 1.0 if language_score is not None else 0.0,
        "language_unavailable": 1.0
        if language_score is None and active_language_url and not language_skipped_reason
        else 0.0,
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

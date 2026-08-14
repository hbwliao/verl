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
import time
import urllib.error
import urllib.request

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu


BAD_TRANSLATION_PATTERNS = (
    "Sila terjemahkan teks sumber daripada Bahasa Inggeris ke Bahasa Melayu",
    "Please translate the source text from Malay to English",
)


def no_need_str(guess_str, chosen=None):
    guess_str = str(guess_str or "")
    guess_lower = guess_str.lower()
    for pattern in BAD_TRANSLATION_PATTERNS:
        if pattern.lower() in guess_lower:
            return -3.0
    if len(guess_str.split()) >= 5 and guess_str.strip().endswith("Sila"):
        return -3.0
    return 0.0


def bleu_reward(pred, answer):
    pred = str(pred).strip() if pred else ""
    answer = str(answer).strip() if answer else ""

    if not pred or not answer:
        return 0.0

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
        return 0.0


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


def _print_commet_warning(data_source, commet_url, commet_error, bleu_score, bad_penalty):
    print(
        "\n"
        + "=" * 96
        + "\n"
        + "[COMET REWARD WARNING] COMET score is unavailable; fallback to BLEU-only reward.\n"
        + f"data_source={data_source}\n"
        + f"commet_url={commet_url}\n"
        + f"commet_error={commet_error or 'COMET model did not return an available score'}\n"
        + f"bleu_score={bleu_score}, bad_penalty={bad_penalty}\n"
        + "=" * 96
        + "\n"
    )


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
    bleu_weight=0.5,
    commet_weight=0.5,
    commet_timeout=30.0,
    rm_timeout=None,
    commet_fail_closed=False,
    commet_on_error_score=None,
    commet_max_retries=0,
    rm_max_retries=None,
    commet_retry_sleep=1.0,
    rm_retry_sleep=None,
    commet_retry_backoff=1.5,
    rm_retry_backoff=None,
    **kwargs,
):
    extra_info = dict(extra_info or {})
    solution_str = str(solution_str or "")
    ground_truth = str(ground_truth or "")

    active_commet_url = commet_url or rm_url
    active_timeout = commet_timeout if rm_timeout is None else rm_timeout
    active_max_retries = commet_max_retries if rm_max_retries is None else rm_max_retries
    active_retry_sleep = commet_retry_sleep if rm_retry_sleep is None else rm_retry_sleep
    active_retry_backoff = commet_retry_backoff if rm_retry_backoff is None else rm_retry_backoff
    active_max_retries = _safe_int(active_max_retries, 0)
    active_retry_sleep = max(0.0, _safe_float(active_retry_sleep, 1.0))
    active_retry_backoff = max(1.0, _safe_float(active_retry_backoff, 1.5))

    bleu_score = bleu_reward(solution_str, ground_truth)
    bad_penalty = no_need_str(solution_str, ground_truth)
    if bad_penalty != 0:
        print(f"\n\n\n*********commet reward caught bad pattern: {bad_penalty}*********\n\n\n")

    commet_score = None
    commet_error = ""
    if active_commet_url:
        for attempt in range(active_max_retries + 1):
            try:
                src_lang, tgt_lang, src_text = _extract_commet_fields(extra_info)
                commet_score = _call_commet_model(
                    commet_url=active_commet_url,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    src_text=src_text,
                    tgt_text=solution_str,
                    ground_truth=ground_truth,
                    data_source=data_source,
                    timeout=active_timeout,
                )
                break
            except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError) as exc:
                commet_error = str(exc)
                if attempt < active_max_retries:
                    sleep_seconds = active_retry_sleep * (active_retry_backoff ** attempt)
                    print(
                        "\n"
                        + "=" * 96
                        + "\n"
                        + "[COMET REWARD RETRY] COMET request failed; retrying before fallback.\n"
                        + f"data_source={data_source}\n"
                        + f"commet_url={active_commet_url}\n"
                        + f"attempt={attempt + 1}/{active_max_retries + 1}, sleep_seconds={sleep_seconds:.2f}\n"
                        + f"commet_error={commet_error}\n"
                        + "=" * 96
                        + "\n"
                    )
                    if sleep_seconds > 0:
                        time.sleep(sleep_seconds)
                    continue

                if commet_fail_closed:
                    raise
                if commet_on_error_score is not None:
                    commet_score = float(commet_on_error_score)
                else:
                    _print_commet_warning(
                        data_source=data_source,
                        commet_url=active_commet_url,
                        commet_error=commet_error,
                        bleu_score=bleu_score,
                        bad_penalty=bad_penalty,
                    )

    if commet_score is None:
        quality_score = float(bleu_score)
    else:
        weight_sum = float(bleu_weight) + float(commet_weight)
        if weight_sum <= 0:
            quality_score = float(bleu_score)
        else:
            quality_score = (
                float(bleu_weight) * float(bleu_score) + float(commet_weight) * float(commet_score)
            ) / weight_sum

    final_score = float(quality_score + bad_penalty)

    return {
        "score": final_score,
        "bleu_score": float(bleu_score),
        "commet_score": float(commet_score) if commet_score is not None else -1.0,
        "commet_available": 1.0 if commet_score is not None else 0.0,
        "bad_penalty": float(bad_penalty),
        "quality_score": float(quality_score),
        "commet_error": commet_error,
    }

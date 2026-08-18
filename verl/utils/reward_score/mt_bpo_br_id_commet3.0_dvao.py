"""BR-ID reward with normalized components for lightweight DVAO.

This file intentionally reuses mt_bpo_br_id_commet3.0.py for the expensive
BLEU/COMET/language/length calls, then exposes normalized component scores for
batch-level DVAO aggregation in the trainer.
"""

from __future__ import annotations

import importlib.util
import hashlib
import re
from pathlib import Path


# Reward component switches. 1 = enabled, 0 = disabled.
# These file-level values are the highest-priority switch source. Training
# scripts may still export similarly named environment variables for legacy
# compatibility, but they do not override the values below.
bleu_reward = 1
spbleu_reward = 1
commet_reward = 0
xcomet_reward = 1
length_reward = 1
lange_detect_reward = 1
llm_reward = 0
type_reward = 0
rag_llm_reward = 0
must_gt_reward = 1
dvao_reward = 1


_BASE_REWARD_PATH = Path(__file__).with_name("mt_bpo_br_id_commet3.0.py")
_BASE_SPEC = importlib.util.spec_from_file_location("_mt_bpo_br_id_commet3_0_base", _BASE_REWARD_PATH)
if _BASE_SPEC is None or _BASE_SPEC.loader is None:
    raise ImportError(f"Cannot load base reward file: {_BASE_REWARD_PATH}")
_BASE_MODULE = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(_BASE_MODULE)

_XCOMET_REWARD_PATH = Path(__file__).with_name("mt_bpo_br_id_Xcommet_reference_3.0.py")
_XCOMET_SPEC = importlib.util.spec_from_file_location("_mt_bpo_br_id_xcommet_reference_3_0", _XCOMET_REWARD_PATH)
if _XCOMET_SPEC is None or _XCOMET_SPEC.loader is None:
    raise ImportError(f"Cannot load XCOMET reward file: {_XCOMET_REWARD_PATH}")
_XCOMET_MODULE = importlib.util.module_from_spec(_XCOMET_SPEC)
_XCOMET_SPEC.loader.exec_module(_XCOMET_MODULE)

_LLM_REWARD_PATH = Path(__file__).with_name("mt_bpo_llm_reward.py")
_LLM_SPEC = importlib.util.spec_from_file_location("_mt_bpo_llm_reward", _LLM_REWARD_PATH)
if _LLM_SPEC is None or _LLM_SPEC.loader is None:
    raise ImportError(f"Cannot load LLM reward file: {_LLM_REWARD_PATH}")
_LLM_MODULE = importlib.util.module_from_spec(_LLM_SPEC)
_LLM_SPEC.loader.exec_module(_LLM_MODULE)


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _clip01(value):
    value = _safe_float(value, 0.0)
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _switch_enabled(value):
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    try:
        return float(value) > 0.5
    except (TypeError, ValueError):
        return bool(value)


def _component_enabled(default_value, env_name):
    return _switch_enabled(default_value)


def _normalize_linear(value, lo, hi):
    value = _safe_float(value, lo)
    if hi <= lo:
        return 0.0
    return _clip01((value - lo) / (hi - lo))


def _normalize_xcomet_score(raw_score, gamma=2.0):
    """Make XCOMET more punitive near 0 while preserving high scores near 1."""
    gamma = max(0.1, _safe_float(gamma, 2.0))
    return _clip01(_clip01(raw_score) ** gamma)


def _repetition_quality_score(
    text,
    min_unit_chars=2,
    max_unit_chars=12,
    moderate_repeat_count=3,
    severe_repeat_count=4,
    single_char_repeat_count=8,
):
    text = re.sub(r"\s+", "", str(text or ""))
    if not text:
        return 1.0, "", 0

    min_unit_chars = max(1, int(_safe_float(min_unit_chars, 2)))
    max_unit_chars = max(min_unit_chars, int(_safe_float(max_unit_chars, 12)))
    moderate_repeat_count = max(2, int(_safe_float(moderate_repeat_count, 3)))
    severe_repeat_count = max(moderate_repeat_count, int(_safe_float(severe_repeat_count, 4)))
    single_char_repeat_count = max(4, int(_safe_float(single_char_repeat_count, 8)))

    # Single repeated letters are common in noisy ecommerce text. Penalize only
    # long alphabetic runs, and ignore punctuation-only runs such as "......".
    single_pattern = re.compile(r"([^\W\d_])\1{" + str(single_char_repeat_count - 1) + r",}", re.UNICODE)
    single_match = single_pattern.search(text)
    if single_match:
        return 0.0, single_match.group(0)[:80], len(single_match.group(0))

    severe_score = 1.0
    severe_match_text = ""
    severe_match_len = 0
    upper_unit = min(max_unit_chars, max(1, len(text) // severe_repeat_count))
    for unit_len in range(upper_unit, min_unit_chars - 1, -1):
        pattern = re.compile(r"(.{" + str(unit_len) + r"})\1{" + str(severe_repeat_count - 1) + r",}", re.UNICODE)
        match = pattern.search(text)
        if match and any(char.isalpha() for char in match.group(1)):
            severe_score = 0.0
            severe_match_text = match.group(0)[:80]
            severe_match_len = len(match.group(0))
            break
    if severe_score <= 0.0:
        return severe_score, severe_match_text, severe_match_len

    upper_unit = min(max_unit_chars, max(1, len(text) // moderate_repeat_count))
    for unit_len in range(upper_unit, min_unit_chars - 1, -1):
        pattern = re.compile(r"(.{" + str(unit_len) + r"})\1{" + str(moderate_repeat_count - 1) + r",}", re.UNICODE)
        match = pattern.search(text)
        if match and any(char.isalpha() for char in match.group(1)):
            return 0.25, match.group(0)[:80], len(match.group(0))

    return 1.0, "", 0


def _available(result, key):
    return _safe_float(result.get(key, 0.0), 0.0) > 0.5


def _first_non_empty(mapping, keys, default=""):
    if not isinstance(mapping, dict):
        return default
    for key in keys:
        value = mapping.get(key)
        if value is not None and str(value).strip():
            return value
    return default


def _uses_spbleu_for_target(extra_info, solution_str, ground_truth):
    target_lang = _first_non_empty(extra_info, ("tgt_lang", "target_lang"), "")
    normalize_lang = getattr(_BASE_MODULE, "_normalize_lang", lambda value: " ".join(str(value or "").lower().split()))
    normalized_lang = normalize_lang(target_lang)
    no_space_langs = set(getattr(_BASE_MODULE, "NO_SPACE_BLEU_LANGUAGES", set()))
    if not no_space_langs:
        no_space_langs = set(getattr(_BASE_MODULE, "CHAR_LENGTH_LANGUAGES", set()))
    if normalized_lang in no_space_langs:
        return True

    contains_no_space_script = getattr(_BASE_MODULE, "_contains_no_space_script", None)
    if contains_no_space_script is None:
        return False
    return bool(contains_no_space_script(solution_str) or contains_no_space_script(ground_truth))


def _weighted_available_score(pairs):
    total = 0.0
    weight_sum = 0.0
    for score, available, weight in pairs:
        if not available:
            continue
        weight = max(0.0, _safe_float(weight, 0.0))
        if weight <= 0.0:
            continue
        total += _clip01(score) * weight
        weight_sum += weight
    if weight_sum <= 0.0:
        return 0.0, 0.0
    return total / weight_sum, weight_sum


def _split_urls(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        values = value
    else:
        values = re.split(r"[\s,;]+", str(value))
    return [str(item).strip() for item in values if str(item).strip()]


def _stable_url_choice(urls, data_source, solution_str, ground_truth, extra_info):
    if not urls:
        return ""
    if len(urls) == 1:
        return urls[0]
    extra_info = extra_info if isinstance(extra_info, dict) else {}
    key = "|".join(
        (
            str(data_source or ""),
            str(extra_info.get("src_text", "") or ""),
            str(solution_str or ""),
            str(ground_truth or ""),
        )
    )
    digest = hashlib.md5(key.encode("utf-8", errors="ignore")).hexdigest()
    return urls[int(digest[:8], 16) % len(urls)]


def _xcomet_kwargs(kwargs, data_source, solution_str, ground_truth, extra_info):
    xkwargs = dict(kwargs)

    xcomet_url_config = xkwargs.pop("xcomet_url", None) or xkwargs.pop("xcomet_rm_url", None)
    xcomet_url = _stable_url_choice(
        _split_urls(xcomet_url_config),
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
    )
    if xcomet_url:
        xkwargs["commet_url"] = xcomet_url
    else:
        xkwargs["commet_url"] = ""
    xkwargs["rm_url"] = ""
    xkwargs["xcomet_selected_url"] = xcomet_url

    alias_pairs = (
        ("xcomet_timeout", "commet_timeout"),
        ("xcomet_rm_timeout", "rm_timeout"),
        ("xcomet_max_retries", "commet_max_retries"),
        ("xcomet_rm_max_retries", "rm_max_retries"),
        ("xcomet_retry_sleep", "commet_retry_sleep"),
        ("xcomet_rm_retry_sleep", "rm_retry_sleep"),
        ("xcomet_retry_backoff", "commet_retry_backoff"),
        ("xcomet_rm_retry_backoff", "rm_retry_backoff"),
        ("xcomet_raw_min", "commet_raw_min"),
        ("xcomet_raw_mid", "commet_raw_mid"),
        ("xcomet_raw_max", "commet_raw_max"),
        ("xcomet_reward_min", "commet_reward_min"),
        ("xcomet_reward_mid", "commet_reward_mid"),
        ("xcomet_reward_max", "commet_reward_max"),
        ("xcomet_negative_curve_strength", "commet_negative_curve_strength"),
        ("xcomet_score_transform", "commet_score_transform"),
        ("empty_target_xcomet_raw_score", "empty_target_commet_raw_score"),
    )
    for source_key, target_key in alias_pairs:
        if source_key in xkwargs:
            xkwargs[target_key] = xkwargs.pop(source_key)

    return xkwargs


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info,
    bleu_weight=0.25,
    spbleu_weight=0.25,
    commet_weight=0.25,
    xcomet_weight=0.25,
    length_weight=0.25,
    language_weight=0.25,
    llm_weight=0.25,
    type_weight=0.25,
    rag_llm_weight=0.25,
    **kwargs,
):
    """Compute normalized reward components.

    The returned ``score`` is only a per-sample fallback. During training,
    RayPPOTrainer detects ``dvao_reward_enabled`` and recomputes the final score
    across each rollout group using component variance as dynamic weights.
    """
    bleu_enabled = _component_enabled(kwargs.get("bleu_reward", bleu_reward), "BLEU_REWARD")
    spbleu_enabled = _component_enabled(kwargs.get("spbleu_reward", spbleu_reward), "SPBLEU_REWARD")
    commet_enabled = _component_enabled(kwargs.get("commet_reward", commet_reward), "COMMET_REWARD")
    xcomet_enabled = _component_enabled(kwargs.get("xcomet_reward", xcomet_reward), "XCOMET_REWARD")
    length_enabled = _component_enabled(kwargs.get("length_reward", length_reward), "LENGTH_REWARD")
    language_enabled = _component_enabled(kwargs.get("language_reward", lange_detect_reward), "LANGE_DETECT_REWARD")
    llm_enabled = _component_enabled(kwargs.get("llm_reward", llm_reward), "LLM_REWARD")
    type_enabled = _component_enabled(kwargs.get("type_reward", type_reward), "TYPE_REWARD")
    rag_llm_enabled = _component_enabled(kwargs.get("rag_llm_reward", rag_llm_reward), "RAG_LLM_REWARD")
    must_gt_enabled = _component_enabled(kwargs.get("must_gt_reward", must_gt_reward), "MUST_GT_REWARD")
    dvao_enabled = _component_enabled(kwargs.get("dvao_reward", dvao_reward), "DVAO_REWARD")
    extra_info = dict(extra_info or {})
    expected_type = _first_non_empty(extra_info, ("type", "scenario_type", "scene_type", "category_type"), "")
    force_spbleu = _switch_enabled(kwargs.get("force_spbleu", False))
    use_spbleu_component = force_spbleu or _uses_spbleu_for_target(extra_info, solution_str, ground_truth)

    base_kwargs = dict(kwargs)
    if not commet_enabled:
        base_kwargs["commet_url"] = ""
        base_kwargs["rm_url"] = ""
    if not language_enabled:
        base_kwargs["language_detect_url"] = ""
        base_kwargs["lang_detect_url"] = ""
    base_kwargs["bleu_tokenizer_mode"] = "spbleu" if use_spbleu_component else "word"

    active_bleu_weight = _safe_float(bleu_weight, 0.25) if bleu_enabled and not use_spbleu_component else 0.0
    active_spbleu_weight = _safe_float(spbleu_weight, 0.25) if spbleu_enabled and use_spbleu_component else 0.0
    active_commet_weight = _safe_float(commet_weight, 0.25) if commet_enabled else 0.0
    active_xcomet_weight = _safe_float(xcomet_weight, 0.25) if xcomet_enabled else 0.0
    active_length_weight = _safe_float(length_weight, 0.25) if length_enabled else 0.0
    active_language_weight = _safe_float(language_weight, 0.25) if language_enabled else 0.0
    active_llm_weight = _safe_float(llm_weight, 0.25) if llm_enabled else 0.0
    active_type_weight = _safe_float(type_weight, 0.25) if type_enabled else 0.0
    active_rag_llm_weight = _safe_float(rag_llm_weight, 0.25) if rag_llm_enabled else 0.0
    active_xcomet_norm_gamma = _safe_float(kwargs.get("xcomet_norm_gamma", 2.0), 2.0)
    active_length_norm_gamma = _safe_float(kwargs.get("length_norm_gamma", 2.0), 2.0)
    repetition_penalty_enabled = _switch_enabled(kwargs.get("length_repetition_penalty", True))

    result = _BASE_MODULE.compute_score(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        bleu_weight=active_spbleu_weight if use_spbleu_component else active_bleu_weight,
        commet_weight=active_commet_weight,
        length_weight=active_length_weight,
        language_weight=active_language_weight,
        **base_kwargs,
    )
    result = dict(result or {})

    xcomet_result = {}
    xcomet_selected_url = ""
    if xcomet_enabled:
        xkwargs = _xcomet_kwargs(
            kwargs,
            data_source=data_source,
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
        )
        xcomet_selected_url = xkwargs.pop("xcomet_selected_url", "")
        xkwargs["bleu_weight"] = 0.0
        xkwargs["commet_weight"] = active_xcomet_weight
        xkwargs["length_weight"] = 0.0
        xkwargs["language_weight"] = 0.0
        xkwargs["language_reward"] = False
        xkwargs["language_reward_enabled"] = False
        xkwargs["language_detect_url"] = ""
        xkwargs["lang_detect_url"] = ""
        xcomet_result = _XCOMET_MODULE.compute_score(
            data_source=data_source,
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
            **xkwargs,
        )
        xcomet_result = dict(xcomet_result or {})

    if llm_enabled:
        # The LLM judge needs the whole GRPO candidate group in one prompt.
        # RayPPOTrainer fills these placeholders with group-level scores before
        # DVAO aggregation. This avoids one external LLM request per candidate.
        result.update(
            {
                "llm_score": 0.0,
                "llm_score_raw": -1.0,
                "llm_available": 0.0,
                "llm_unavailable": 1.0,
                "llm_error": "pending_group_level_llm_reward",
                "llm_finish_reason": "",
                "llm_model": str(kwargs.get("llm_model") or _LLM_MODULE.DEFAULT_COMPASS_MODEL),
                "llm_cache_hit": 0.0,
            }
        )

    if type_enabled:
        type_expected = getattr(_LLM_MODULE, "normalize_type_label", lambda value: str(value or "").strip())(expected_type)
        if expected_type and type_expected:
            # The type classifier also needs the whole GRPO candidate group in
            # one prompt. RayPPOTrainer fills these placeholders before DVAO.
            result.update(
                {
                    "type_score": 0.0,
                    "type_reward_bonus": 0.0,
                    "type_expected": str(type_expected),
                    "type_predicted": "",
                    "type_available": 0.0,
                    "type_unavailable": 1.0,
                    "type_error": "pending_group_level_type_reward",
                    "type_finish_reason": "",
                    "type_model": str(
                        kwargs.get("type_model")
                        or kwargs.get("llm_model")
                        or _LLM_MODULE.DEFAULT_COMPASS_MODEL
                    ),
                    "type_cache_hit": 0.0,
                }
            )
        else:
            result.update(
                {
                    "type_score": 0.0,
                    "type_reward_bonus": 0.0,
                    "type_expected": str(expected_type or ""),
                    "type_predicted": "",
                    "type_available": 0.0,
                    "type_unavailable": 0.0,
                    "type_error": "",
                    "type_finish_reason": "missing_expected_type",
                    "type_model": str(
                        kwargs.get("type_model")
                        or kwargs.get("llm_model")
                        or _LLM_MODULE.DEFAULT_COMPASS_MODEL
                    ),
                    "type_cache_hit": 0.0,
                }
            )

    if rag_llm_enabled:
        result.update(
            {
                "rag_llm_score": 0.0,
                "rag_llm_available": 0.0,
                "rag_llm_unavailable": 1.0,
                "rag_llm_error": "pending_group_level_rag_llm_reward",
                "rag_llm_finish_reason": "",
                "rag_llm_model": str(
                    kwargs.get("rag_llm_model")
                    or kwargs.get("llm_model")
                    or _LLM_MODULE.DEFAULT_COMPASS_MODEL
                ),
                "rag_llm_cache_hit": 0.0,
                "rag_llm_available_dims": 0.0,
                "rag_llm_total_dims": float(len(getattr(_LLM_MODULE, "DEFAULT_RAG_LLM_DIMENSIONS", ()))),
            }
        )
        for dim in getattr(_LLM_MODULE, "DEFAULT_RAG_LLM_DIMENSIONS", ()):
            result[f"rag_llm_{dim}_score"] = 0.0
            result[f"rag_llm_{dim}_available"] = 0.0
            result[f"rag_llm_{dim}_raw"] = -1.0

    result["spbleu_score"] = result.get("bleu_score", -1.0) if use_spbleu_component else -1.0
    result["spbleu_available"] = result.get("bleu_available", 0.0) if use_spbleu_component else 0.0
    result["spbleu_tokenizer"] = result.get("bleu_tokenizer", "")
    result["use_spbleu_component"] = 1.0 if use_spbleu_component else 0.0

    if not bleu_enabled or use_spbleu_component:
        result["bleu_available"] = 0.0
    if not spbleu_enabled or not use_spbleu_component:
        result["spbleu_available"] = 0.0
    if not commet_enabled:
        result["commet_available"] = 0.0
        result["commet_unavailable"] = 0.0
    if not length_enabled:
        result["length_available"] = 0.0
    if not language_enabled:
        result["language_available"] = 0.0
        result["language_unavailable"] = 0.0
    if not llm_enabled:
        result["llm_available"] = 0.0
        result["llm_unavailable"] = 0.0
    if not type_enabled:
        result["type_available"] = 0.0
        result["type_unavailable"] = 0.0
        result["type_reward_bonus"] = 0.0
    if not rag_llm_enabled:
        result["rag_llm_available"] = 0.0
        result["rag_llm_unavailable"] = 0.0
    if not must_gt_enabled:
        result["must_gt_input_matched"] = 0.0
        result["must_gt_reference_matched"] = 0.0
        result["must_gt_reward_bonus"] = 0.0
        result["must_gt_fixed_bonus_disabled"] = 0.0

    bleu_available = bleu_enabled and _available(result, "bleu_available")
    spbleu_available = spbleu_enabled and _available(result, "spbleu_available")
    commet_available = commet_enabled and _available(result, "commet_available")
    xcomet_available = xcomet_enabled and _available(xcomet_result, "commet_available")
    length_available = length_enabled and _available(result, "length_available")
    language_available = language_enabled and _available(result, "language_available")
    llm_available = llm_enabled and _available(result, "llm_available")
    type_available = type_enabled and _available(result, "type_available")
    rag_llm_available = rag_llm_enabled and _available(result, "rag_llm_available")

    bleu_norm = _clip01(result.get("bleu_score", 0.0)) if bleu_available else 0.0
    spbleu_norm = _clip01(result.get("spbleu_score", 0.0)) if spbleu_available else 0.0

    if commet_available:
        commet_raw = _safe_float(result.get("commet_raw_score", -1.0), -1.0)
        if commet_raw >= 0.0:
            commet_norm = _normalize_linear(
                commet_raw,
                _safe_float(result.get("commet_raw_min", 0.0), 0.0),
                _safe_float(result.get("commet_raw_max", 1.0), 1.0),
            )
        else:
            commet_norm = _normalize_linear(
                result.get("commet_score", 0.0),
                _safe_float(result.get("commet_reward_min", -5.0), -5.0),
                _safe_float(result.get("commet_reward_max", 2.0), 2.0),
            )
    else:
        commet_norm = 0.0

    if xcomet_available:
        xcomet_raw = _safe_float(xcomet_result.get("commet_raw_score", -1.0), -1.0)
        xcomet_norm = _normalize_xcomet_score(xcomet_raw, active_xcomet_norm_gamma)
    else:
        xcomet_norm = 0.0

    length_base_norm = (
        _normalize_linear(
            result.get("length_score", -3.0),
            _safe_float(result.get("length_reward_min", -3.0), -3.0),
            _safe_float(result.get("length_reward_max", 1.0), 1.0),
        )
        if length_available
        else 0.0
    )
    length_base_norm = _clip01(length_base_norm ** max(0.1, active_length_norm_gamma)) if length_available else 0.0
    repetition_score, repetition_match, repetition_match_len = (
        _repetition_quality_score(
            solution_str,
            min_unit_chars=kwargs.get("length_repetition_min_unit_chars", 2),
            max_unit_chars=kwargs.get("length_repetition_max_unit_chars", 12),
            moderate_repeat_count=kwargs.get("length_repetition_moderate_count", 3),
            severe_repeat_count=kwargs.get("length_repetition_severe_count", 4),
            single_char_repeat_count=kwargs.get("length_repetition_single_char_count", 8),
        )
        if repetition_penalty_enabled
        else (1.0, "", 0)
    )
    if length_available:
        length_norm = min(length_base_norm, repetition_score)
    elif length_enabled and repetition_score < 1.0:
        length_available = True
        length_norm = repetition_score
    else:
        length_norm = 0.0
    language_norm = _normalize_linear(result.get("language_score", -2.0), -2.0, 1.0) if language_available else 0.0
    llm_norm = _clip01(result.get("llm_score", 0.0)) if llm_available else 0.0
    type_norm = _clip01(result.get("type_score", 0.0)) if type_available else 0.0
    rag_llm_norm = _clip01(result.get("rag_llm_score", 0.0)) if rag_llm_available else 0.0

    fallback_score, fallback_active_weight = _weighted_available_score(
        (
            (bleu_norm, bleu_available, active_bleu_weight),
            (spbleu_norm, spbleu_available, active_spbleu_weight),
            (commet_norm, commet_available, active_commet_weight),
            (xcomet_norm, xcomet_available, active_xcomet_weight),
            (length_norm, length_available, active_length_weight),
            (language_norm, language_available, active_language_weight),
            (llm_norm, llm_available, active_llm_weight),
            (type_norm, type_available, active_type_weight),
            (rag_llm_norm, rag_llm_available, active_rag_llm_weight),
        )
    )

    result.update(
        {
            "score": float(fallback_score),
            "quality_score": float(fallback_score),
            "base_score": float(fallback_score),
            "active_reward_weight": float(fallback_active_weight),
            "dvao_reward_enabled": 1.0 if dvao_enabled else 0.0,
            "spbleu_triggered": 1.0 if use_spbleu_component else 0.0,
            "reward_switch_bleu": 1.0 if bleu_enabled else 0.0,
            "reward_switch_spbleu": 1.0 if spbleu_enabled else 0.0,
            "reward_switch_commet": 1.0 if commet_enabled else 0.0,
            "reward_switch_xcomet": 1.0 if xcomet_enabled else 0.0,
            "reward_switch_length": 1.0 if length_enabled else 0.0,
            "reward_switch_language": 1.0 if language_enabled else 0.0,
            "reward_switch_llm": 1.0 if llm_enabled else 0.0,
            "reward_switch_type": 1.0 if type_enabled else 0.0,
            "reward_switch_rag_llm": 1.0 if rag_llm_enabled else 0.0,
            "reward_switch_must_gt": 1.0 if must_gt_enabled else 0.0,
            "reward_switch_dvao": 1.0 if dvao_enabled else 0.0,
            "dvao_score": float(fallback_score),
            "dvao_bleu_score": float(bleu_norm),
            "dvao_bleu_available": 1.0 if bleu_available else 0.0,
            "dvao_spbleu_score": float(spbleu_norm),
            "dvao_spbleu_available": 1.0 if spbleu_available else 0.0,
            "dvao_commet_score": float(commet_norm),
            "dvao_commet_available": 1.0 if commet_available else 0.0,
            "dvao_xcomet_score": float(xcomet_norm),
            "dvao_xcomet_available": 1.0 if xcomet_available else 0.0,
            "dvao_length_score": float(length_norm),
            "dvao_length_available": 1.0 if length_available else 0.0,
            "dvao_length_base_score": float(length_base_norm),
            "dvao_length_norm_gamma": float(active_length_norm_gamma),
            "dvao_length_repetition_score": float(repetition_score),
            "dvao_length_repetition_penalty": 1.0 if repetition_score < 1.0 else 0.0,
            "dvao_length_repetition_match_len": float(repetition_match_len),
            "dvao_length_repetition_match": str(repetition_match),
            "dvao_language_score": float(language_norm),
            "dvao_language_available": 1.0 if language_available else 0.0,
            "dvao_llm_score": float(llm_norm),
            "dvao_llm_available": 1.0 if llm_available else 0.0,
            "dvao_type_score": float(type_norm),
            "dvao_type_available": 1.0 if type_available else 0.0,
            "dvao_rag_llm_score": float(rag_llm_norm),
            "dvao_rag_llm_available": 1.0 if rag_llm_available else 0.0,
            "dvao_static_bleu_weight": float(active_bleu_weight),
            "dvao_static_spbleu_weight": float(active_spbleu_weight),
            "dvao_static_commet_weight": float(active_commet_weight),
            "dvao_static_xcomet_weight": float(active_xcomet_weight),
            "dvao_static_length_weight": float(active_length_weight),
            "dvao_static_language_weight": float(active_language_weight),
            "dvao_static_llm_weight": float(active_llm_weight),
            "dvao_static_type_weight": float(active_type_weight),
            "dvao_static_rag_llm_weight": float(active_rag_llm_weight),
            "xcomet_raw_score": float(xcomet_result.get("commet_raw_score", -1.0)) if xcomet_result else -1.0,
            "xcomet_score": float(xcomet_result.get("commet_score", -1.0)) if xcomet_result else -1.0,
            "xcomet_score_mode": str(xcomet_result.get("commet_score_mode", "")) if xcomet_result else "",
            "xcomet_norm_gamma": float(active_xcomet_norm_gamma),
            "xcomet_raw_min": float(xcomet_result.get("commet_raw_min", 0.0)) if xcomet_result else 0.0,
            "xcomet_raw_mid": float(xcomet_result.get("commet_raw_mid", 0.5)) if xcomet_result else 0.5,
            "xcomet_raw_max": float(xcomet_result.get("commet_raw_max", 1.0)) if xcomet_result else 1.0,
            "xcomet_reward_min": float(xcomet_result.get("commet_reward_min", -5.0)) if xcomet_result else -5.0,
            "xcomet_reward_mid": float(xcomet_result.get("commet_reward_mid", 0.0)) if xcomet_result else 0.0,
            "xcomet_reward_max": float(xcomet_result.get("commet_reward_max", 2.0)) if xcomet_result else 2.0,
            "xcomet_available": 1.0 if xcomet_available else 0.0,
            "xcomet_unavailable": float(xcomet_result.get("commet_unavailable", 0.0)) if xcomet_result else 0.0,
            "xcomet_error": str(xcomet_result.get("commet_error", "")) if xcomet_result else "",
            "xcomet_selected_url": str(xcomet_selected_url),
        }
    )
    return result

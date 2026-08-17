"""BR-ID reward with normalized components for lightweight DVAO.

This file intentionally reuses mt_bpo_br_id_commet3.0.py for the expensive
BLEU/COMET/language/length calls, then exposes normalized component scores for
batch-level DVAO aggregation in the trainer.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path


# Reward component switches. 1 = enabled, 0 = disabled.
# Environment variables with the same meaning can override these values:
# BLEU_REWARD, COMMET_REWARD, LENGTH_REWARD, LANGE_DETECT_REWARD,
# LLM_REWARD, MUST_GT_REWARD, DVAO_REWARD.
bleu_reward = 1
commet_reward = 1
length_reward = 1
lange_detect_reward = 1
llm_reward = 1
must_gt_reward = 1
dvao_reward = 1


_BASE_REWARD_PATH = Path(__file__).with_name("mt_bpo_br_id_commet3.0.py")
_BASE_SPEC = importlib.util.spec_from_file_location("_mt_bpo_br_id_commet3_0_base", _BASE_REWARD_PATH)
if _BASE_SPEC is None or _BASE_SPEC.loader is None:
    raise ImportError(f"Cannot load base reward file: {_BASE_REWARD_PATH}")
_BASE_MODULE = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(_BASE_MODULE)

_LLM_REWARD_PATH = Path(__file__).with_name("mt_bpo_llm_reward_gemini.py")
_LLM_SPEC = importlib.util.spec_from_file_location("_mt_bpo_llm_reward_gemini", _LLM_REWARD_PATH)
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
    return _switch_enabled(os.environ.get(env_name, default_value))


def _normalize_linear(value, lo, hi):
    value = _safe_float(value, lo)
    if hi <= lo:
        return 0.0
    return _clip01((value - lo) / (hi - lo))


def _available(result, key):
    return _safe_float(result.get(key, 0.0), 0.0) > 0.5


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


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info,
    bleu_weight=0.25,
    commet_weight=0.25,
    length_weight=0.25,
    language_weight=0.25,
    llm_weight=0.25,
    **kwargs,
):
    """Compute normalized reward components.

    The returned ``score`` is only a per-sample fallback. During training,
    RayPPOTrainer detects ``dvao_reward_enabled`` and recomputes the final score
    across each rollout group using component variance as dynamic weights.
    """
    bleu_enabled = _component_enabled(bleu_reward, "BLEU_REWARD")
    commet_enabled = _component_enabled(commet_reward, "COMMET_REWARD")
    length_enabled = _component_enabled(length_reward, "LENGTH_REWARD")
    language_enabled = _component_enabled(lange_detect_reward, "LANGE_DETECT_REWARD")
    llm_enabled = _component_enabled(llm_reward, "LLM_REWARD")
    must_gt_enabled = _component_enabled(must_gt_reward, "MUST_GT_REWARD")
    dvao_enabled = _component_enabled(dvao_reward, "DVAO_REWARD")

    base_kwargs = dict(kwargs)
    if not commet_enabled:
        base_kwargs["commet_url"] = ""
        base_kwargs["rm_url"] = ""
    if not language_enabled:
        base_kwargs["language_detect_url"] = ""
        base_kwargs["lang_detect_url"] = ""

    active_bleu_weight = _safe_float(bleu_weight, 0.25) if bleu_enabled else 0.0
    active_commet_weight = _safe_float(commet_weight, 0.25) if commet_enabled else 0.0
    active_length_weight = _safe_float(length_weight, 0.25) if length_enabled else 0.0
    active_language_weight = _safe_float(language_weight, 0.25) if language_enabled else 0.0
    active_llm_weight = _safe_float(llm_weight, 0.25) if llm_enabled else 0.0

    result = _BASE_MODULE.compute_score(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        bleu_weight=active_bleu_weight,
        commet_weight=active_commet_weight,
        length_weight=active_length_weight,
        language_weight=active_language_weight,
        **base_kwargs,
    )
    result = dict(result or {})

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

    if not bleu_enabled:
        result["bleu_available"] = 0.0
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
    if not must_gt_enabled:
        result["must_gt_input_matched"] = 0.0
        result["must_gt_reference_matched"] = 0.0
        result["must_gt_reward_bonus"] = 0.0
        result["must_gt_fixed_bonus_disabled"] = 0.0

    bleu_available = bleu_enabled and _available(result, "bleu_available")
    commet_available = commet_enabled and _available(result, "commet_available")
    length_available = length_enabled and _available(result, "length_available")
    language_available = language_enabled and _available(result, "language_available")
    llm_available = llm_enabled and _available(result, "llm_available")

    bleu_norm = _clip01(result.get("bleu_score", 0.0)) if bleu_available else 0.0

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

    length_norm = (
        _normalize_linear(
            result.get("length_score", -3.0),
            _safe_float(result.get("length_reward_min", -3.0), -3.0),
            _safe_float(result.get("length_reward_max", 1.0), 1.0),
        )
        if length_available
        else 0.0
    )
    language_norm = _normalize_linear(result.get("language_score", -2.0), -2.0, 1.0) if language_available else 0.0
    llm_norm = _clip01(result.get("llm_score", 0.0)) if llm_available else 0.0

    fallback_score, fallback_active_weight = _weighted_available_score(
        (
            (bleu_norm, bleu_available, active_bleu_weight),
            (commet_norm, commet_available, active_commet_weight),
            (length_norm, length_available, active_length_weight),
            (language_norm, language_available, active_language_weight),
            (llm_norm, llm_available, active_llm_weight),
        )
    )

    result.update(
        {
            "score": float(fallback_score),
            "quality_score": float(fallback_score),
            "base_score": float(fallback_score),
            "active_reward_weight": float(fallback_active_weight),
            "dvao_reward_enabled": 1.0 if dvao_enabled else 0.0,
            "reward_switch_bleu": 1.0 if bleu_enabled else 0.0,
            "reward_switch_commet": 1.0 if commet_enabled else 0.0,
            "reward_switch_length": 1.0 if length_enabled else 0.0,
            "reward_switch_language": 1.0 if language_enabled else 0.0,
            "reward_switch_llm": 1.0 if llm_enabled else 0.0,
            "reward_switch_must_gt": 1.0 if must_gt_enabled else 0.0,
            "reward_switch_dvao": 1.0 if dvao_enabled else 0.0,
            "dvao_score": float(fallback_score),
            "dvao_bleu_score": float(bleu_norm),
            "dvao_bleu_available": 1.0 if bleu_available else 0.0,
            "dvao_commet_score": float(commet_norm),
            "dvao_commet_available": 1.0 if commet_available else 0.0,
            "dvao_length_score": float(length_norm),
            "dvao_length_available": 1.0 if length_available else 0.0,
            "dvao_language_score": float(language_norm),
            "dvao_language_available": 1.0 if language_available else 0.0,
            "dvao_llm_score": float(llm_norm),
            "dvao_llm_available": 1.0 if llm_available else 0.0,
            "dvao_static_bleu_weight": float(active_bleu_weight),
            "dvao_static_commet_weight": float(active_commet_weight),
            "dvao_static_length_weight": float(active_length_weight),
            "dvao_static_language_weight": float(active_language_weight),
            "dvao_static_llm_weight": float(active_llm_weight),
        }
    )
    return result

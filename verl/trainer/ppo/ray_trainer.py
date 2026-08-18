# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""
PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import importlib.util
import os
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pprint import pprint
from typing import Any, Optional

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.checkpoint_engine import CheckpointEngineManager
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup, ResourcePoolManager
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_variance_proxy_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import extract_reward
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.config import FSDPEngineConfig
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding


_VERL_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DEFAULT_MUST_GT_INPUT_PATH = os.path.join(
    _VERL_PROJECT_ROOT,
    "examples",
    "grpo_trainer",
    "vi-km-9b",
    "vi_km_must_gt.txt",
)
_MUST_GT_INPUT_CACHE = {}
_LLM_REWARD_MODULE_CACHE = {}


def _normalize_must_gt_text(value):
    return " ".join(str(value or "").strip().split())


def _short_log_text(value, max_chars=160):
    text = _normalize_must_gt_text(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...(truncated)"


def _env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _reward_verbose_log():
    return _env_bool("REWARD_VERBOSE_LOG", False)


def _reward_step_summary_enabled():
    return _env_bool("REWARD_STEP_SUMMARY", True)


def _load_must_gt_inputs(path=None):
    path = str(path or os.environ.get("MUST_GT_INPUT_PATH") or DEFAULT_MUST_GT_INPUT_PATH)
    if not path:
        return set()

    try:
        stat = os.stat(path)
        cache_key = (path, stat.st_mtime_ns, stat.st_size)
    except OSError:
        cache_key = (path, None, None)

    cached = _MUST_GT_INPUT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    must_inputs = set()
    try:
        with open(path, encoding="utf-8") as file:
            for line in file:
                normalized_line = _normalize_must_gt_text(line)
                if normalized_line:
                    must_inputs.add(normalized_line)
    except OSError:
        must_inputs = set()

    _MUST_GT_INPUT_CACHE.clear()
    _MUST_GT_INPUT_CACHE[cache_key] = must_inputs
    return must_inputs


def _is_must_gt_extra_info(extra_info):
    if not isinstance(extra_info, dict):
        return False
    src_text = _normalize_must_gt_text(extra_info.get("src_text", ""))
    if not src_text:
        return False
    return src_text in _load_must_gt_inputs()


def _load_llm_reward_module(reward_path=None):
    if reward_path:
        module_path = os.path.join(os.path.dirname(str(reward_path)), "mt_bpo_llm_reward.py")
    else:
        module_path = os.path.join(
            _VERL_PROJECT_ROOT,
            "verl",
            "utils",
            "reward_score",
            "mt_bpo_llm_reward.py",
        )
    module_path = os.path.abspath(module_path)
    cached = _LLM_REWARD_MODULE_CACHE.get(module_path)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location("_verl_mt_bpo_llm_reward", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load LLM reward module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _LLM_REWARD_MODULE_CACHE[module_path] = module
    return module


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    response_mask = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
) -> DataProto:
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.get("reweight_method"),
                config.pf_ppo.get("weight_pow"),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # Initialize the mask for GRPO calculation
        grpo_calculation_mask = data.batch["response_mask"]

        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]
        # GDPO: pass raw data for per-dimension reward extraction
        if adv_estimator in (AdvantageEstimator.GDPO, "gdpo"):
            adv_kwargs["non_tensor_batch"] = data.non_tensor_batch
            adv_kwargs["batch"] = data.batch
        # Add sum_pi_squared for Optimal Token Baseline
        if adv_estimator in (AdvantageEstimator.OPTIMAL_TOKEN_BASELINE, AdvantageEstimator.TIR_OPTIMAL_TOKEN_BASELINE):
            # Check if sum_pi_squared is available
            assert "sum_pi_squared" in data.batch, (
                "Step-dependent optimal baseline requires sum_pi_squared from actor. "
                "Please set actor.calculate_sum_pi_squared=True in config."
            )
            adv_kwargs["sum_pi_squared"] = data.batch["sum_pi_squared"]
            # Get pre-computed rollout IS weights if available
            rollout_is_weights = data.batch.get("rollout_is_weights", None)
            adv_kwargs["rollout_is_weights"] = rollout_is_weights

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    """Distributed PPO trainer using Ray for scalable reinforcement learning.

    This trainer orchestrates distributed PPO training across multiple nodes and GPUs,
    managing actor rollouts, critic training, and reward computation with Ray backend.
    Supports various model architectures including FSDP, Megatron, vLLM, and SGLang integration.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping or Role.ActorRolloutRef in role_worker_mapping, (
                f"{role_worker_mapping.keys()=}"
            )

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.config)

        self.use_rm = need_reward_model(self.config)

        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        self.ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self.use_prefix_grouper = self.config.actor_rollout_ref.actor.get("use_prefix_grouper", False)
        self.use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

        self.checkpoint_manager = None

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("train_max_samples", -1),
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("val_max_samples", -1),
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        num_workers = self.config.data["dataloader_num_workers"]

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=num_workers,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        def _json_safe(value):
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().tolist()
            if isinstance(value, dict):
                return {str(k): _json_safe(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_json_safe(v) for v in value]
            return value

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "gts": gts,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        lines = []
        for i in range(n):
            entry = {k: _json_safe(v[i]) for k, v in base_data.items()}
            lines.append(json.dumps(entry, ensure_ascii=False))

        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"Dumped generations to {filename}")

    def _log_rollout_data(
        self, batch: DataProto, reward_extra_infos_dict: dict, timing_raw: dict, rollout_data_dir: str
    ):
        """Log rollout data to disk.
        Args:
            batch (DataProto): The batch containing rollout data
            reward_extra_infos_dict (dict): Additional reward information to log
            timing_raw (dict): Timing information for profiling
            rollout_data_dir (str): Directory path to save the rollout data
        """
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
            sample_gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]

            reward_extra_infos_to_dump = reward_extra_infos_dict.copy()
            if "request_id" in batch.non_tensor_batch:
                reward_extra_infos_dict.setdefault(
                    "request_id",
                    batch.non_tensor_batch["request_id"].tolist(),
                )

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=sample_gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_to_dump,
                dump_path=rollout_data_dir,
            )

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _get_gen_batch(self, batch: DataProto) -> DataProto:
        reward_keys = set({"data_source", "reward_model", "extra_info", "uid"}) & batch.non_tensor_batch.keys()

        # pop those keys for generation
        batch_keys_to_pop = []
        non_tensor_batch_keys_to_pop = set(batch.non_tensor_batch.keys()) - reward_keys
        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=list(non_tensor_batch_keys_to_pop),
        )

        # For agent loop, we need reward model keys to compute score.
        gen_batch.non_tensor_batch.update(batch.non_tensor_batch)

        return gen_batch

    def _inject_ground_truth_for_duplicate_groups(self, batch):
        """When all n rollout responses in a GRPO group are identical,
        replace the last one with the tokenized ground_truth to provide
        a contrastive learning signal for GRPO training."""
        force_must_gt_input = OmegaConf.select(
            self.config, "gt_injection.force_must_gt_input", default=True
        )
        force_must_gt_input = str(force_must_gt_input).strip().lower() in {"1", "true", "yes", "y", "on"}
        duplicate_injection_enabled = OmegaConf.select(
            self.config, "gt_injection.duplicate_response", default=True
        )
        duplicate_injection_enabled = str(duplicate_injection_enabled).strip().lower() in {"1", "true", "yes", "y", "on"}
        if not force_must_gt_input and not duplicate_injection_enabled:
            return batch

        n = self.config.actor_rollout_ref.rollout.n
        if n <= 1:
            return batch

        bsz = batch.batch["responses"].shape[0]
        num_groups = bsz // n
        max_response_length = batch.batch["responses"].shape[1]
        max_prompt_length = batch.batch["prompts"].shape[1]

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id

        eos_token_id = self.tokenizer.eos_token_id

        injected_count = 0
        duplicate_injected_count = 0
        must_gt_injected_count = 0

        for g in range(num_groups):
            start_idx = g * n
            end_idx = start_idx + n

            group_responses = batch.batch["responses"][start_idx:end_idx]
            extra_info = batch.non_tensor_batch.get("extra_info", None)
            must_gt_input = False
            if force_must_gt_input and extra_info is not None and start_idx < len(extra_info):
                must_gt_input = _is_must_gt_extra_info(extra_info[start_idx])

            all_same = all(
                torch.equal(group_responses[0], group_responses[i])
                for i in range(1, n)
            )
            if (not duplicate_injection_enabled or not all_same) and not must_gt_input:
                continue

            reward_model_info = batch.non_tensor_batch.get("reward_model", None)
            if reward_model_info is None:
                continue
            gt_entry = reward_model_info[start_idx]
            if not isinstance(gt_entry, dict) or "ground_truth" not in gt_entry:
                continue

            gt_text = str(gt_entry["ground_truth"])
            if not gt_text.strip():
                continue

            gt_tokens = self.tokenizer.encode(gt_text, add_special_tokens=False)
            gt_tokens = gt_tokens + [eos_token_id]
            gt_tokens = gt_tokens[:max_response_length]
            gt_len = len(gt_tokens)
            gt_padded = gt_tokens + [pad_token_id] * (max_response_length - gt_len)
            gt_response = torch.tensor(gt_padded, dtype=batch.batch["responses"].dtype)

            replace_idx = end_idx - 1

            batch.batch["responses"][replace_idx] = gt_response

            prompt_tokens = batch.batch["prompts"][replace_idx]
            batch.batch["input_ids"][replace_idx] = torch.cat([prompt_tokens, gt_response])

            prompt_mask = batch.batch["attention_mask"][replace_idx, :max_prompt_length]
            response_mask = torch.zeros(max_response_length, dtype=prompt_mask.dtype)
            response_mask[:gt_len] = 1
            batch.batch["attention_mask"][replace_idx] = torch.cat([prompt_mask, response_mask])

            pos_ids = batch.batch["position_ids"][replace_idx]
            if pos_ids.dim() == 1:
                new_attn = batch.batch["attention_mask"][replace_idx]
                batch.batch["position_ids"][replace_idx] = torch.cumsum(new_attn, dim=-1) - 1
                batch.batch["position_ids"][replace_idx][new_attn == 0] = 0

            if "rollout_log_probs" in batch.batch:
                batch.batch["rollout_log_probs"][replace_idx] = 0.0

            injected_count += 1
            if all_same:
                duplicate_injected_count += 1
            if must_gt_input:
                must_gt_injected_count += 1
                src_text_for_log = ""
                if extra_info is not None and start_idx < len(extra_info) and isinstance(extra_info[start_idx], dict):
                    src_text_for_log = extra_info[start_idx].get("src_text", "")
                if _reward_verbose_log():
                    print(
                        "\n"
                        + "=" * 96
                        + "\n"
                        + "[GT-Inject][Strong-Anchor] must_gt_input_data triggered GT injection.\n"
                        + f"global_step={getattr(self, 'global_steps', 'unknown')}\n"
                        + f"group_idx={g}, replace_idx={replace_idx}, rollout_n={n}\n"
                        + f"duplicate_group={all_same}\n"
                        + f"ground_truth_chars={len(gt_text)}, ground_truth_tokens={gt_len}\n"
                        + f"src_text={_short_log_text(src_text_for_log)}\n"
                        + "=" * 96
                        + "\n"
                    )

        if injected_count > 0:
            print(f"[GT-Inject] Replaced last response with ground_truth in "
                  f"{injected_count}/{num_groups} groups "
                  f"(duplicate={duplicate_injected_count}, must_gt={must_gt_injected_count})")
        if must_gt_injected_count > 0:
            print(f"[GT-Inject] must_gt_input_data forced ground_truth replacement in "
                  f"{must_gt_injected_count}/{num_groups} groups")

        return batch

    def _fill_group_llm_reward_scores(self, batch, reward_extra_infos_dict):
        """Call the LLM judge once per GRPO group and fill per-candidate scores."""
        llm_switch = reward_extra_infos_dict.get("reward_switch_llm")
        uids = batch.non_tensor_batch.get("uid", None)
        if llm_switch is None or uids is None:
            return reward_extra_infos_dict

        def _is_enabled(value):
            if isinstance(value, str):
                return value.strip().lower() in {"1", "1.0", "true", "yes"}
            try:
                return float(value) > 0.5
            except (TypeError, ValueError):
                return bool(value)

        llm_enabled_mask = np.array([_is_enabled(value) for value in np.asarray(llm_switch)], dtype=bool)
        num_samples = len(uids)
        if len(llm_enabled_mask) != num_samples or not llm_enabled_mask.any():
            return reward_extra_infos_dict

        try:
            reward_fn_cfg = self.config.reward.get("custom_reward_function") or {}
            reward_path = reward_fn_cfg.get("path")
            reward_kwargs_cfg = reward_fn_cfg.get("reward_kwargs", {}) or {}
            reward_kwargs = OmegaConf.to_container(reward_kwargs_cfg, resolve=True)
            if not isinstance(reward_kwargs, dict):
                reward_kwargs = {}
        except Exception:
            reward_path = None
            reward_kwargs = {}

        try:
            llm_module = _load_llm_reward_module(reward_path)
        except Exception as exc:
            error = f"load LLM reward module failed: {exc}"
            reward_extra_infos_dict["llm_error"] = np.array([error] * num_samples, dtype=object)
            reward_extra_infos_dict["llm_available"] = np.zeros(num_samples, dtype=np.float32)
            reward_extra_infos_dict["llm_unavailable"] = np.ones(num_samples, dtype=np.float32)
            reward_extra_infos_dict["dvao_llm_available"] = np.zeros(num_samples, dtype=np.float32)
            return reward_extra_infos_dict

        response_token_ids = batch.batch["responses"].detach().cpu().tolist()
        candidate_texts_all = self.tokenizer.batch_decode(response_token_ids, skip_special_tokens=True)
        extra_infos = batch.non_tensor_batch.get("extra_info", np.array([{}] * num_samples, dtype=object))
        reward_models = batch.non_tensor_batch.get("reward_model", np.array([{}] * num_samples, dtype=object))

        llm_scores = np.zeros(num_samples, dtype=np.float32)
        llm_raw_scores = np.full(num_samples, -1.0, dtype=np.float32)
        llm_available = np.zeros(num_samples, dtype=np.float32)
        llm_unavailable = np.ones(num_samples, dtype=np.float32)
        llm_errors = np.array([""] * num_samples, dtype=object)
        llm_finish_reasons = np.array([""] * num_samples, dtype=object)
        llm_models = np.array([""] * num_samples, dtype=object)
        llm_cache_hits = np.zeros(num_samples, dtype=np.float32)

        group_to_indices = defaultdict(list)
        for idx, uid in enumerate(uids):
            group_to_indices[str(uid)].append(idx)

        def _extra_value(extra_info, key, default=""):
            if isinstance(extra_info, dict):
                value = extra_info.get(key, default)
                return "" if value is None else str(value)
            return default

        def _ground_truth(reward_model):
            if isinstance(reward_model, dict):
                value = reward_model.get("ground_truth", "")
                return "" if value is None else str(value)
            return ""

        def _safe_int(value, default):
            try:
                return int(value)
            except (TypeError, ValueError):
                return int(default)

        def _safe_float(value, default):
            try:
                return float(value)
            except (TypeError, ValueError):
                return float(default)

        is_validation = bool(batch.meta_info.get("validate", False))
        group_items = []
        for uid, indices in group_to_indices.items():
            first_idx = indices[0]
            if not llm_enabled_mask[first_idx]:
                continue
            group_items.append((uid, indices))

        if is_validation and group_items:
            sample_ratio = _safe_float(reward_kwargs.get("llm_validation_sample_ratio", 0.3), 0.3)
            sample_ratio = min(1.0, max(0.0, sample_ratio))
            configured_limit = _safe_int(reward_kwargs.get("llm_validation_max_samples", 3000), 3000)
            if not hasattr(self, "_llm_validation_remaining"):
                self._llm_validation_remaining = max(0, configured_limit)
            remaining = max(0, int(self._llm_validation_remaining))
            target_samples = min(
                remaining,
                max(0, int(np.ceil(sum(len(indices) for _, indices in group_items) * sample_ratio))),
            )
            if target_samples <= 0:
                group_items = []
            else:
                rng = np.random.RandomState(int(getattr(self, "global_steps", 0)) + 1729)
                order = rng.permutation(len(group_items)).tolist()
                sampled_items = []
                sampled_samples = 0
                for item_idx in order:
                    uid, indices = group_items[item_idx]
                    if sampled_samples + len(indices) > target_samples and sampled_items:
                        continue
                    sampled_items.append((uid, indices))
                    sampled_samples += len(indices)
                    if sampled_samples >= target_samples:
                        break
                group_items = sampled_items
                self._llm_validation_remaining = max(0, remaining - sampled_samples)
                skipped = num_samples - sampled_samples
                print(
                    "[LLM-Reward][Validation] sample external judge calls: "
                    f"selected_samples={sampled_samples}, skipped_samples={skipped}, "
                    f"remaining_budget={self._llm_validation_remaining}, "
                    f"sample_ratio={sample_ratio}, max_samples={configured_limit}"
                )

        def _empty_group_results(indices, error):
            return [
                {
                    "llm_score": 0.0,
                    "llm_score_raw": -1.0,
                    "llm_available": 0.0,
                    "llm_unavailable": 1.0,
                    "llm_error": str(error),
                    "llm_finish_reason": "",
                    "llm_model": str(reward_kwargs.get("llm_model", "")),
                    "llm_cache_hit": 0.0,
                }
                for _ in indices
            ]

        def _call_group(indices):
            first_idx = indices[0]
            first_extra = extra_infos[first_idx] if first_idx < len(extra_infos) else {}
            src_text = _extra_value(first_extra, "src_text")
            src_lang = (
                _extra_value(first_extra, "src_lang")
                or _extra_value(first_extra, "source_lang_type")
                or _extra_value(first_extra, "lang_type")
            )
            tgt_lang = _extra_value(first_extra, "tgt_lang")
            rejected_text = _extra_value(first_extra, "rejected")
            reference_text = _ground_truth(reward_models[first_idx] if first_idx < len(reward_models) else {})
            candidate_texts = [candidate_texts_all[idx] for idx in indices]

            try:
                return llm_module.compute_llm_reward_batch(
                    src_text=src_text,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    reference_text=reference_text,
                    rejected_text=rejected_text,
                    candidate_texts=candidate_texts,
                    api_key=reward_kwargs.get("llm_api_key"),
                    base_url=reward_kwargs.get("llm_base_url"),
                    model=reward_kwargs.get("llm_model"),
                    timeout=reward_kwargs.get("llm_timeout", llm_module.DEFAULT_LLM_TIMEOUT),
                    max_retries=reward_kwargs.get("llm_max_retries", llm_module.DEFAULT_LLM_MAX_RETRIES),
                    retry_sleep=reward_kwargs.get("llm_retry_sleep", llm_module.DEFAULT_LLM_RETRY_SLEEP),
                    retry_backoff=reward_kwargs.get("llm_retry_backoff", llm_module.DEFAULT_LLM_RETRY_BACKOFF),
                    max_tokens=reward_kwargs.get("llm_max_tokens", llm_module.DEFAULT_LLM_MAX_TOKENS),
                    temperature=reward_kwargs.get("llm_temperature", llm_module.DEFAULT_LLM_TEMPERATURE),
                    rate_limit_per_minute=reward_kwargs.get(
                        "llm_rate_limit_per_minute",
                        llm_module.DEFAULT_LLM_RATE_LIMIT_PER_MINUTE,
                    ),
                    cache_size=reward_kwargs.get("llm_cache_size", llm_module.DEFAULT_LLM_CACHE_SIZE),
                )
            except Exception as exc:
                return _empty_group_results(indices, exc)

        def _store_group_results(indices, group_results):
            if len(group_results) != len(indices):
                group_results = _empty_group_results(
                    indices,
                    f"LLM reward result length mismatch: expected={len(indices)}, got={len(group_results)}",
                )

            for sample_idx, result in zip(indices, group_results, strict=True):
                llm_scores[sample_idx] = float(result.get("llm_score", 0.0))
                llm_raw_scores[sample_idx] = float(result.get("llm_score_raw", -1.0))
                llm_available[sample_idx] = float(result.get("llm_available", 0.0))
                llm_unavailable[sample_idx] = float(result.get("llm_unavailable", 1.0))
                llm_errors[sample_idx] = str(result.get("llm_error", ""))
                llm_finish_reasons[sample_idx] = str(result.get("llm_finish_reason", ""))
                llm_models[sample_idx] = str(result.get("llm_model", ""))
                llm_cache_hits[sample_idx] = float(result.get("llm_cache_hit", 0.0) or 0.0)

        max_workers_key = "llm_validation_max_workers" if is_validation else "llm_max_workers"
        max_workers = max(
            1,
            _safe_int(
                reward_kwargs.get(
                    max_workers_key,
                    reward_kwargs.get("llm_max_workers", llm_module.DEFAULT_LLM_MAX_WORKERS),
                ),
                1,
            ),
        )
        if group_items:
            print(
                "[LLM-Reward] external judge group calls: "
                f"groups={len(group_items)}, samples={sum(len(indices) for _, indices in group_items)}, "
                f"max_workers={max_workers}, validate={is_validation}"
            )
        if len(group_items) <= 1 or max_workers <= 1:
            for _, indices in group_items:
                _store_group_results(indices, _call_group(indices))
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(group_items))) as executor:
                future_to_indices = {
                    executor.submit(_call_group, indices): indices
                    for _, indices in group_items
                }
                for future in as_completed(future_to_indices):
                    indices = future_to_indices[future]
                    try:
                        group_results = future.result()
                    except Exception as exc:
                        group_results = _empty_group_results(indices, exc)
                    _store_group_results(indices, group_results)

        reward_extra_infos_dict["llm_score"] = llm_scores
        reward_extra_infos_dict["llm_score_raw"] = llm_raw_scores
        reward_extra_infos_dict["llm_available"] = llm_available
        reward_extra_infos_dict["llm_unavailable"] = llm_unavailable
        reward_extra_infos_dict["llm_error"] = llm_errors
        reward_extra_infos_dict["llm_finish_reason"] = llm_finish_reasons
        reward_extra_infos_dict["llm_model"] = llm_models
        reward_extra_infos_dict["llm_cache_hit"] = llm_cache_hits
        reward_extra_infos_dict["dvao_llm_score"] = llm_scores
        reward_extra_infos_dict["dvao_llm_available"] = llm_available

        return reward_extra_infos_dict

    def _fill_group_type_reward_scores(self, batch, reward_extra_infos_dict):
        """Call the LLM type classifier once per GRPO group and fill scores."""
        type_switch = reward_extra_infos_dict.get("reward_switch_type")
        uids = batch.non_tensor_batch.get("uid", None)
        if type_switch is None or uids is None:
            return reward_extra_infos_dict

        def _is_enabled(value):
            if isinstance(value, str):
                return value.strip().lower() in {"1", "1.0", "true", "yes"}
            try:
                return float(value) > 0.5
            except (TypeError, ValueError):
                return bool(value)

        type_enabled_mask = np.array([_is_enabled(value) for value in np.asarray(type_switch)], dtype=bool)
        num_samples = len(uids)
        if len(type_enabled_mask) != num_samples or not type_enabled_mask.any():
            return reward_extra_infos_dict

        try:
            reward_fn_cfg = self.config.reward.get("custom_reward_function") or {}
            reward_path = reward_fn_cfg.get("path")
            reward_kwargs_cfg = reward_fn_cfg.get("reward_kwargs", {}) or {}
            reward_kwargs = OmegaConf.to_container(reward_kwargs_cfg, resolve=True)
            if not isinstance(reward_kwargs, dict):
                reward_kwargs = {}
        except Exception:
            reward_path = None
            reward_kwargs = {}

        try:
            llm_module = _load_llm_reward_module(reward_path)
        except Exception as exc:
            error = f"load LLM reward module failed: {exc}"
            reward_extra_infos_dict["type_error"] = np.array([error] * num_samples, dtype=object)
            reward_extra_infos_dict["type_available"] = np.zeros(num_samples, dtype=np.float32)
            reward_extra_infos_dict["type_unavailable"] = np.ones(num_samples, dtype=np.float32)
            reward_extra_infos_dict["dvao_type_available"] = np.zeros(num_samples, dtype=np.float32)
            return reward_extra_infos_dict

        if not hasattr(llm_module, "compute_type_reward_batch"):
            error = "LLM reward module does not provide compute_type_reward_batch"
            reward_extra_infos_dict["type_error"] = np.array([error] * num_samples, dtype=object)
            reward_extra_infos_dict["type_available"] = np.zeros(num_samples, dtype=np.float32)
            reward_extra_infos_dict["type_unavailable"] = np.ones(num_samples, dtype=np.float32)
            reward_extra_infos_dict["dvao_type_available"] = np.zeros(num_samples, dtype=np.float32)
            return reward_extra_infos_dict

        response_token_ids = batch.batch["responses"].detach().cpu().tolist()
        candidate_texts_all = self.tokenizer.batch_decode(response_token_ids, skip_special_tokens=True)
        extra_infos = batch.non_tensor_batch.get("extra_info", np.array([{}] * num_samples, dtype=object))

        type_scores = np.zeros(num_samples, dtype=np.float32)
        type_bonus = np.zeros(num_samples, dtype=np.float32)
        type_available = np.zeros(num_samples, dtype=np.float32)
        type_unavailable = np.ones(num_samples, dtype=np.float32)
        type_errors = np.array([""] * num_samples, dtype=object)
        type_finish_reasons = np.array([""] * num_samples, dtype=object)
        type_models = np.array([""] * num_samples, dtype=object)
        type_cache_hits = np.zeros(num_samples, dtype=np.float32)
        type_expected = np.array([""] * num_samples, dtype=object)
        type_predicted = np.array([""] * num_samples, dtype=object)

        group_to_indices = defaultdict(list)
        for idx, uid in enumerate(uids):
            group_to_indices[str(uid)].append(idx)

        def _extra_value(extra_info, key, default=""):
            if isinstance(extra_info, dict):
                value = extra_info.get(key, default)
                return "" if value is None else str(value)
            return default

        def _first_extra_value(extra_info, keys, default=""):
            for key in keys:
                value = _extra_value(extra_info, key, "")
                if value.strip():
                    return value
            return default

        def _safe_int(value, default):
            try:
                return int(value)
            except (TypeError, ValueError):
                return int(default)

        def _safe_float(value, default):
            try:
                return float(value)
            except (TypeError, ValueError):
                return float(default)

        def _type_labels(value):
            if value is None:
                return getattr(llm_module, "DEFAULT_TYPE_LABELS", ("餐饮", "其他"))
            if isinstance(value, (list, tuple)):
                labels = [str(item).strip() for item in value if str(item).strip()]
            else:
                labels = [item.strip() for item in str(value).split(",") if item.strip()]
            return tuple(labels) or getattr(llm_module, "DEFAULT_TYPE_LABELS", ("餐饮", "其他"))

        is_validation = bool(batch.meta_info.get("validate", False))
        group_items = []
        for uid, indices in group_to_indices.items():
            first_idx = indices[0]
            if not type_enabled_mask[first_idx]:
                continue
            group_items.append((uid, indices))

        if is_validation and group_items:
            sample_ratio = _safe_float(
                reward_kwargs.get("type_validation_sample_ratio", reward_kwargs.get("llm_validation_sample_ratio", 0.3)),
                0.3,
            )
            sample_ratio = min(1.0, max(0.0, sample_ratio))
            configured_limit = _safe_int(
                reward_kwargs.get("type_validation_max_samples", reward_kwargs.get("llm_validation_max_samples", 3000)),
                3000,
            )
            if not hasattr(self, "_type_validation_remaining"):
                self._type_validation_remaining = max(0, configured_limit)
            remaining = max(0, int(self._type_validation_remaining))
            target_samples = min(
                remaining,
                max(0, int(np.ceil(sum(len(indices) for _, indices in group_items) * sample_ratio))),
            )
            if target_samples <= 0:
                group_items = []
            else:
                rng = np.random.RandomState(int(getattr(self, "global_steps", 0)) + 2718)
                order = rng.permutation(len(group_items)).tolist()
                sampled_items = []
                sampled_samples = 0
                for item_idx in order:
                    uid, indices = group_items[item_idx]
                    if sampled_samples + len(indices) > target_samples and sampled_items:
                        continue
                    sampled_items.append((uid, indices))
                    sampled_samples += len(indices)
                    if sampled_samples >= target_samples:
                        break
                group_items = sampled_items
                self._type_validation_remaining = max(0, remaining - sampled_samples)
                skipped = num_samples - sampled_samples
                print(
                    "[Type-Reward][Validation] sample external classifier calls: "
                    f"selected_samples={sampled_samples}, skipped_samples={skipped}, "
                    f"remaining_budget={self._type_validation_remaining}, "
                    f"sample_ratio={sample_ratio}, max_samples={configured_limit}"
                )

        def _empty_group_results(indices, error):
            model = str(reward_kwargs.get("type_model") or reward_kwargs.get("llm_model", ""))
            return [
                {
                    "type_score": 0.0,
                    "type_reward_bonus": 0.0,
                    "type_expected": "",
                    "type_predicted": "",
                    "type_available": 0.0,
                    "type_unavailable": 1.0,
                    "type_error": str(error),
                    "type_finish_reason": "",
                    "type_model": model,
                    "type_cache_hit": 0.0,
                }
                for _ in indices
            ]

        def _call_group(indices):
            first_idx = indices[0]
            first_extra = extra_infos[first_idx] if first_idx < len(extra_infos) else {}
            src_text = _extra_value(first_extra, "src_text")
            src_lang = (
                _extra_value(first_extra, "src_lang")
                or _extra_value(first_extra, "source_lang_type")
                or _extra_value(first_extra, "lang_type")
            )
            tgt_lang = _extra_value(first_extra, "tgt_lang")
            expected_type = _first_extra_value(first_extra, ("type", "scenario_type", "scene_type", "category_type"))
            candidate_texts = [candidate_texts_all[idx] for idx in indices]

            try:
                return llm_module.compute_type_reward_batch(
                    src_text=src_text,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    candidate_texts=candidate_texts,
                    expected_type=expected_type,
                    api_key=reward_kwargs.get("type_api_key", reward_kwargs.get("llm_api_key")),
                    base_url=reward_kwargs.get("type_base_url", reward_kwargs.get("llm_base_url")),
                    model=reward_kwargs.get("type_model", reward_kwargs.get("llm_model")),
                    timeout=reward_kwargs.get("type_timeout", reward_kwargs.get("llm_timeout", llm_module.DEFAULT_LLM_TIMEOUT)),
                    max_retries=reward_kwargs.get(
                        "type_max_retries",
                        reward_kwargs.get("llm_max_retries", llm_module.DEFAULT_LLM_MAX_RETRIES),
                    ),
                    retry_sleep=reward_kwargs.get(
                        "type_retry_sleep",
                        reward_kwargs.get("llm_retry_sleep", llm_module.DEFAULT_LLM_RETRY_SLEEP),
                    ),
                    retry_backoff=reward_kwargs.get(
                        "type_retry_backoff",
                        reward_kwargs.get("llm_retry_backoff", llm_module.DEFAULT_LLM_RETRY_BACKOFF),
                    ),
                    max_tokens=reward_kwargs.get("type_max_tokens", 512),
                    temperature=reward_kwargs.get(
                        "type_temperature",
                        reward_kwargs.get("llm_temperature", llm_module.DEFAULT_LLM_TEMPERATURE),
                    ),
                    rate_limit_per_minute=reward_kwargs.get(
                        "type_rate_limit_per_minute",
                        reward_kwargs.get("llm_rate_limit_per_minute", llm_module.DEFAULT_LLM_RATE_LIMIT_PER_MINUTE),
                    ),
                    cache_size=reward_kwargs.get("type_cache_size", reward_kwargs.get("llm_cache_size", llm_module.DEFAULT_LLM_CACHE_SIZE)),
                    reward_bonus=reward_kwargs.get("type_reward_bonus", 3.0),
                    type_labels=_type_labels(reward_kwargs.get("type_labels")),
                )
            except Exception as exc:
                return _empty_group_results(indices, exc)

        def _store_group_results(indices, group_results):
            if len(group_results) != len(indices):
                group_results = _empty_group_results(
                    indices,
                    f"Type reward result length mismatch: expected={len(indices)}, got={len(group_results)}",
                )

            for sample_idx, result in zip(indices, group_results, strict=True):
                type_scores[sample_idx] = float(result.get("type_score", 0.0))
                type_bonus[sample_idx] = float(result.get("type_reward_bonus", 0.0))
                type_available[sample_idx] = float(result.get("type_available", 0.0))
                type_unavailable[sample_idx] = float(result.get("type_unavailable", 1.0))
                type_errors[sample_idx] = str(result.get("type_error", ""))
                type_finish_reasons[sample_idx] = str(result.get("type_finish_reason", ""))
                type_models[sample_idx] = str(result.get("type_model", ""))
                type_cache_hits[sample_idx] = float(result.get("type_cache_hit", 0.0) or 0.0)
                type_expected[sample_idx] = str(result.get("type_expected", ""))
                type_predicted[sample_idx] = str(result.get("type_predicted", ""))

        max_workers_key = "type_validation_max_workers" if is_validation else "type_max_workers"
        max_workers = max(
            1,
            _safe_int(
                reward_kwargs.get(
                    max_workers_key,
                    reward_kwargs.get("type_max_workers", reward_kwargs.get("llm_max_workers", llm_module.DEFAULT_LLM_MAX_WORKERS)),
                ),
                1,
            ),
        )
        if group_items:
            print(
                "[Type-Reward] external classifier group calls: "
                f"groups={len(group_items)}, samples={sum(len(indices) for _, indices in group_items)}, "
                f"max_workers={max_workers}, validate={is_validation}"
            )
        if len(group_items) <= 1 or max_workers <= 1:
            for _, indices in group_items:
                _store_group_results(indices, _call_group(indices))
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(group_items))) as executor:
                future_to_indices = {
                    executor.submit(_call_group, indices): indices
                    for _, indices in group_items
                }
                for future in as_completed(future_to_indices):
                    indices = future_to_indices[future]
                    try:
                        group_results = future.result()
                    except Exception as exc:
                        group_results = _empty_group_results(indices, exc)
                    _store_group_results(indices, group_results)

        reward_extra_infos_dict["type_score"] = type_scores
        reward_extra_infos_dict["type_reward_bonus"] = type_bonus
        reward_extra_infos_dict["type_available"] = type_available
        reward_extra_infos_dict["type_unavailable"] = type_unavailable
        reward_extra_infos_dict["type_error"] = type_errors
        reward_extra_infos_dict["type_finish_reason"] = type_finish_reasons
        reward_extra_infos_dict["type_model"] = type_models
        reward_extra_infos_dict["type_cache_hit"] = type_cache_hits
        reward_extra_infos_dict["type_expected"] = type_expected
        reward_extra_infos_dict["type_predicted"] = type_predicted
        reward_extra_infos_dict["dvao_type_score"] = type_scores
        reward_extra_infos_dict["dvao_type_available"] = type_available

        return reward_extra_infos_dict

    def _fill_group_rag_llm_reward_scores(self, batch, reward_extra_infos_dict):
        """Call RAG-aware LLM judges once per GRPO group and fill per-candidate scores."""
        rag_switch = reward_extra_infos_dict.get("reward_switch_rag_llm")
        uids = batch.non_tensor_batch.get("uid", None)
        if rag_switch is None or uids is None:
            return reward_extra_infos_dict

        def _is_enabled(value):
            if isinstance(value, str):
                return value.strip().lower() in {"1", "1.0", "true", "yes"}
            try:
                return float(value) > 0.5
            except (TypeError, ValueError):
                return bool(value)

        rag_enabled_mask = np.array([_is_enabled(value) for value in np.asarray(rag_switch)], dtype=bool)
        num_samples = len(uids)
        if len(rag_enabled_mask) != num_samples or not rag_enabled_mask.any():
            return reward_extra_infos_dict

        try:
            reward_fn_cfg = self.config.reward.get("custom_reward_function") or {}
            reward_path = reward_fn_cfg.get("path")
            reward_kwargs_cfg = reward_fn_cfg.get("reward_kwargs", {}) or {}
            reward_kwargs = OmegaConf.to_container(reward_kwargs_cfg, resolve=True)
            if not isinstance(reward_kwargs, dict):
                reward_kwargs = {}
        except Exception:
            reward_path = None
            reward_kwargs = {}

        try:
            llm_module = _load_llm_reward_module(reward_path)
        except Exception as exc:
            error = f"load RAG LLM reward module failed: {exc}"
            reward_extra_infos_dict["rag_llm_error"] = np.array([error] * num_samples, dtype=object)
            reward_extra_infos_dict["rag_llm_available"] = np.zeros(num_samples, dtype=np.float32)
            reward_extra_infos_dict["rag_llm_unavailable"] = np.ones(num_samples, dtype=np.float32)
            reward_extra_infos_dict["dvao_rag_llm_available"] = np.zeros(num_samples, dtype=np.float32)
            return reward_extra_infos_dict

        if not hasattr(llm_module, "compute_rag_llm_reward_batch"):
            error = "LLM reward module does not provide compute_rag_llm_reward_batch"
            reward_extra_infos_dict["rag_llm_error"] = np.array([error] * num_samples, dtype=object)
            reward_extra_infos_dict["rag_llm_available"] = np.zeros(num_samples, dtype=np.float32)
            reward_extra_infos_dict["rag_llm_unavailable"] = np.ones(num_samples, dtype=np.float32)
            reward_extra_infos_dict["dvao_rag_llm_available"] = np.zeros(num_samples, dtype=np.float32)
            return reward_extra_infos_dict

        dimensions = tuple(getattr(llm_module, "DEFAULT_RAG_LLM_DIMENSIONS", ()))
        response_token_ids = batch.batch["responses"].detach().cpu().tolist()
        candidate_texts_all = self.tokenizer.batch_decode(response_token_ids, skip_special_tokens=True)
        extra_infos = batch.non_tensor_batch.get("extra_info", np.array([{}] * num_samples, dtype=object))

        rag_scores = np.zeros(num_samples, dtype=np.float32)
        rag_available = np.zeros(num_samples, dtype=np.float32)
        rag_unavailable = np.ones(num_samples, dtype=np.float32)
        rag_errors = np.array([""] * num_samples, dtype=object)
        rag_finish_reasons = np.array([""] * num_samples, dtype=object)
        rag_models = np.array([""] * num_samples, dtype=object)
        rag_cache_hits = np.zeros(num_samples, dtype=np.float32)
        rag_available_dims = np.zeros(num_samples, dtype=np.float32)
        rag_total_dims = np.zeros(num_samples, dtype=np.float32)
        dim_scores = {dim: np.zeros(num_samples, dtype=np.float32) for dim in dimensions}
        dim_available = {dim: np.zeros(num_samples, dtype=np.float32) for dim in dimensions}
        dim_raw = {dim: np.full(num_samples, -1.0, dtype=np.float32) for dim in dimensions}

        group_to_indices = defaultdict(list)
        for idx, uid in enumerate(uids):
            group_to_indices[str(uid)].append(idx)

        def _extra_value(extra_info, key, default=""):
            if isinstance(extra_info, dict):
                value = extra_info.get(key, default)
                return "" if value is None else str(value)
            return default

        def _raw_extra_value(extra_info, key, default=None):
            if isinstance(extra_info, dict):
                return extra_info.get(key, default)
            return default

        def _safe_int(value, default):
            try:
                return int(value)
            except (TypeError, ValueError):
                return int(default)

        def _safe_float(value, default):
            try:
                return float(value)
            except (TypeError, ValueError):
                return float(default)

        is_validation = bool(batch.meta_info.get("validate", False))
        group_items = []
        for uid, indices in group_to_indices.items():
            first_idx = indices[0]
            if not rag_enabled_mask[first_idx]:
                continue
            group_items.append((uid, indices))

        if is_validation and group_items:
            sample_ratio = _safe_float(
                reward_kwargs.get("rag_llm_validation_sample_ratio", reward_kwargs.get("llm_validation_sample_ratio", 0.3)),
                0.3,
            )
            sample_ratio = min(1.0, max(0.0, sample_ratio))
            configured_limit = _safe_int(
                reward_kwargs.get("rag_llm_validation_max_samples", reward_kwargs.get("llm_validation_max_samples", 3000)),
                3000,
            )
            if not hasattr(self, "_rag_llm_validation_remaining"):
                self._rag_llm_validation_remaining = max(0, configured_limit)
            remaining = max(0, int(self._rag_llm_validation_remaining))
            target_samples = min(
                remaining,
                max(0, int(np.ceil(sum(len(indices) for _, indices in group_items) * sample_ratio))),
            )
            if target_samples <= 0:
                group_items = []
            else:
                rng = np.random.RandomState(int(getattr(self, "global_steps", 0)) + 3141)
                order = rng.permutation(len(group_items)).tolist()
                sampled_items = []
                sampled_samples = 0
                for item_idx in order:
                    uid, indices = group_items[item_idx]
                    if sampled_samples + len(indices) > target_samples and sampled_items:
                        continue
                    sampled_items.append((uid, indices))
                    sampled_samples += len(indices)
                    if sampled_samples >= target_samples:
                        break
                group_items = sampled_items
                self._rag_llm_validation_remaining = max(0, remaining - sampled_samples)
                skipped = num_samples - sampled_samples
                print(
                    "[RAG-LLM-Reward][Validation] sample external judge calls: "
                    f"selected_samples={sampled_samples}, skipped_samples={skipped}, "
                    f"remaining_budget={self._rag_llm_validation_remaining}, "
                    f"sample_ratio={sample_ratio}, max_samples={configured_limit}"
                )

        def _empty_group_results(indices, error):
            model = str(reward_kwargs.get("rag_llm_model") or reward_kwargs.get("llm_model", ""))
            total_dims = float(len(dimensions))
            return [
                {
                    "rag_llm_score": 0.0,
                    "rag_llm_available": 0.0,
                    "rag_llm_unavailable": 1.0,
                    "rag_llm_error": str(error),
                    "rag_llm_finish_reason": "",
                    "rag_llm_model": model,
                    "rag_llm_cache_hit": 0.0,
                    "rag_llm_available_dims": 0.0,
                    "rag_llm_total_dims": total_dims,
                }
                for _ in indices
            ]

        def _call_group(indices):
            first_idx = indices[0]
            first_extra = extra_infos[first_idx] if first_idx < len(extra_infos) else {}
            src_text = _extra_value(first_extra, "src_text")
            src_lang = (
                _extra_value(first_extra, "src_lang")
                or _extra_value(first_extra, "source_lang_type")
                or _extra_value(first_extra, "lang_type")
            )
            tgt_lang = _extra_value(first_extra, "tgt_lang")
            examples = _raw_extra_value(first_extra, "examples", None)
            candidate_texts = [candidate_texts_all[idx] for idx in indices]

            try:
                return llm_module.compute_rag_llm_reward_batch(
                    src_text=src_text,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    examples=examples,
                    candidate_texts=candidate_texts,
                    api_key=reward_kwargs.get("rag_llm_api_key", reward_kwargs.get("llm_api_key")),
                    base_url=reward_kwargs.get("rag_llm_base_url", reward_kwargs.get("llm_base_url")),
                    model=reward_kwargs.get("rag_llm_model", reward_kwargs.get("llm_model")),
                    timeout=reward_kwargs.get("rag_llm_timeout", reward_kwargs.get("llm_timeout", llm_module.DEFAULT_LLM_TIMEOUT)),
                    max_retries=reward_kwargs.get(
                        "rag_llm_max_retries",
                        reward_kwargs.get("llm_max_retries", llm_module.DEFAULT_LLM_MAX_RETRIES),
                    ),
                    retry_sleep=reward_kwargs.get(
                        "rag_llm_retry_sleep",
                        reward_kwargs.get("llm_retry_sleep", llm_module.DEFAULT_LLM_RETRY_SLEEP),
                    ),
                    retry_backoff=reward_kwargs.get(
                        "rag_llm_retry_backoff",
                        reward_kwargs.get("llm_retry_backoff", llm_module.DEFAULT_LLM_RETRY_BACKOFF),
                    ),
                    max_tokens=reward_kwargs.get("rag_llm_max_tokens", reward_kwargs.get("llm_max_tokens", llm_module.DEFAULT_LLM_MAX_TOKENS)),
                    temperature=reward_kwargs.get(
                        "rag_llm_temperature",
                        reward_kwargs.get("llm_temperature", llm_module.DEFAULT_LLM_TEMPERATURE),
                    ),
                    rate_limit_per_minute=reward_kwargs.get(
                        "rag_llm_rate_limit_per_minute",
                        reward_kwargs.get("llm_rate_limit_per_minute", llm_module.DEFAULT_LLM_RATE_LIMIT_PER_MINUTE),
                    ),
                    cache_size=reward_kwargs.get(
                        "rag_llm_cache_size",
                        reward_kwargs.get("llm_cache_size", llm_module.DEFAULT_LLM_CACHE_SIZE),
                    ),
                    dimensions=reward_kwargs.get("rag_llm_dimensions"),
                    dimension_weights=reward_kwargs.get("rag_llm_dimension_weights"),
                    max_examples=reward_kwargs.get("rag_llm_max_examples", 8),
                    dimension_max_workers=reward_kwargs.get("rag_llm_dimension_max_workers", len(dimensions)),
                )
            except Exception as exc:
                return _empty_group_results(indices, exc)

        def _store_group_results(indices, group_results):
            if len(group_results) != len(indices):
                group_results = _empty_group_results(
                    indices,
                    f"RAG LLM reward result length mismatch: expected={len(indices)}, got={len(group_results)}",
                )

            for sample_idx, result in zip(indices, group_results, strict=True):
                rag_scores[sample_idx] = float(result.get("rag_llm_score", 0.0))
                rag_available[sample_idx] = float(result.get("rag_llm_available", 0.0))
                rag_unavailable[sample_idx] = float(result.get("rag_llm_unavailable", 1.0))
                rag_errors[sample_idx] = str(result.get("rag_llm_error", ""))
                rag_finish_reasons[sample_idx] = str(result.get("rag_llm_finish_reason", ""))
                rag_models[sample_idx] = str(result.get("rag_llm_model", ""))
                rag_cache_hits[sample_idx] = float(result.get("rag_llm_cache_hit", 0.0) or 0.0)
                rag_available_dims[sample_idx] = float(result.get("rag_llm_available_dims", 0.0) or 0.0)
                rag_total_dims[sample_idx] = float(result.get("rag_llm_total_dims", len(dimensions)) or 0.0)
                for dim in dimensions:
                    dim_scores[dim][sample_idx] = float(result.get(f"rag_llm_{dim}_score", 0.0))
                    dim_available[dim][sample_idx] = float(result.get(f"rag_llm_{dim}_available", 0.0))
                    dim_raw[dim][sample_idx] = float(result.get(f"rag_llm_{dim}_raw", -1.0))

        max_workers_key = "rag_llm_validation_max_workers" if is_validation else "rag_llm_max_workers"
        max_workers = max(
            1,
            _safe_int(
                reward_kwargs.get(
                    max_workers_key,
                    reward_kwargs.get("rag_llm_max_workers", reward_kwargs.get("llm_max_workers", 8)),
                ),
                1,
            ),
        )
        if group_items:
            print(
                "[RAG-LLM-Reward] external judge group calls: "
                f"groups={len(group_items)}, samples={sum(len(indices) for _, indices in group_items)}, "
                f"dimensions={len(dimensions)}, llm_calls={len(group_items) * len(dimensions)}, "
                f"max_workers={max_workers}, validate={is_validation}"
            )
        if len(group_items) <= 1 or max_workers <= 1:
            for _, indices in group_items:
                _store_group_results(indices, _call_group(indices))
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(group_items))) as executor:
                future_to_indices = {
                    executor.submit(_call_group, indices): indices
                    for _, indices in group_items
                }
                for future in as_completed(future_to_indices):
                    indices = future_to_indices[future]
                    try:
                        group_results = future.result()
                    except Exception as exc:
                        group_results = _empty_group_results(indices, exc)
                    _store_group_results(indices, group_results)

        reward_extra_infos_dict["rag_llm_score"] = rag_scores
        reward_extra_infos_dict["rag_llm_available"] = rag_available
        reward_extra_infos_dict["rag_llm_unavailable"] = rag_unavailable
        reward_extra_infos_dict["rag_llm_error"] = rag_errors
        reward_extra_infos_dict["rag_llm_finish_reason"] = rag_finish_reasons
        reward_extra_infos_dict["rag_llm_model"] = rag_models
        reward_extra_infos_dict["rag_llm_cache_hit"] = rag_cache_hits
        reward_extra_infos_dict["rag_llm_available_dims"] = rag_available_dims
        reward_extra_infos_dict["rag_llm_total_dims"] = rag_total_dims
        for dim in dimensions:
            reward_extra_infos_dict[f"rag_llm_{dim}_score"] = dim_scores[dim]
            reward_extra_infos_dict[f"rag_llm_{dim}_available"] = dim_available[dim]
            reward_extra_infos_dict[f"rag_llm_{dim}_raw"] = dim_raw[dim]
        reward_extra_infos_dict["dvao_rag_llm_score"] = rag_scores
        reward_extra_infos_dict["dvao_rag_llm_available"] = rag_available

        return reward_extra_infos_dict

    def _adjust_dvao_reward_scores(self, batch, reward_tensor, reward_extra_infos_dict):
        """Recompute final reward with lightweight DVAO group-variance weights.

        Custom reward functions are called per sample, so they cannot know the
        variance of reward components inside a rollout group. The DVAO reward
        file returns normalized component scores and this method performs the
        group-level dynamic aggregation.
        """
        enabled = reward_extra_infos_dict.get("dvao_reward_enabled")
        uids = batch.non_tensor_batch.get("uid", None)
        if enabled is None or uids is None:
            return reward_tensor, reward_extra_infos_dict

        enabled_arr = np.asarray(enabled)
        if len(enabled_arr) != reward_tensor.shape[0] or len(uids) != reward_tensor.shape[0]:
            print(
                "[DVAO-Reward] Skip dynamic reward aggregation due to shape mismatch: "
                f"enabled_len={len(enabled_arr)}, uid_len={len(uids)}, batch={reward_tensor.shape[0]}"
            )
            return reward_tensor, reward_extra_infos_dict

        def _is_enabled(value):
            if isinstance(value, str):
                return value.strip().lower() in {"1", "1.0", "true", "yes"}
            try:
                return float(value) > 0.5
            except (TypeError, ValueError):
                return bool(value)

        enabled_mask = np.array([_is_enabled(value) for value in enabled_arr], dtype=bool)
        if not enabled_mask.any():
            return reward_tensor, reward_extra_infos_dict

        reward_extra_infos_dict = self._fill_group_llm_reward_scores(batch, reward_extra_infos_dict)
        reward_extra_infos_dict = self._fill_group_type_reward_scores(batch, reward_extra_infos_dict)
        reward_extra_infos_dict = self._fill_group_rag_llm_reward_scores(batch, reward_extra_infos_dict)

        component_specs = [
            ("bleu", "dvao_bleu_score", "dvao_bleu_available", "dvao_static_bleu_weight"),
            ("commet", "dvao_commet_score", "dvao_commet_available", "dvao_static_commet_weight"),
            ("length", "dvao_length_score", "dvao_length_available", "dvao_static_length_weight"),
            ("language", "dvao_language_score", "dvao_language_available", "dvao_static_language_weight"),
        ]
        if "dvao_spbleu_score" in reward_extra_infos_dict:
            component_specs.insert(
                1,
                ("spbleu", "dvao_spbleu_score", "dvao_spbleu_available", "dvao_static_spbleu_weight"),
            )
        if "dvao_xcomet_score" in reward_extra_infos_dict:
            component_specs.append(("xcomet", "dvao_xcomet_score", "dvao_xcomet_available", "dvao_static_xcomet_weight"))
        if "dvao_llm_score" in reward_extra_infos_dict:
            component_specs.append(("llm", "dvao_llm_score", "dvao_llm_available", "dvao_static_llm_weight"))
        if "dvao_type_score" in reward_extra_infos_dict:
            component_specs.append(("type", "dvao_type_score", "dvao_type_available", "dvao_static_type_weight"))
        if "dvao_rag_llm_score" in reward_extra_infos_dict:
            component_specs.append(("rag_llm", "dvao_rag_llm_score", "dvao_rag_llm_available", "dvao_static_rag_llm_weight"))

        component_names = [spec[0] for spec in component_specs]
        component_keys = [spec[1] for spec in component_specs]
        available_keys = [spec[2] for spec in component_specs]
        static_weight_keys = [spec[3] for spec in component_specs]
        if any(key not in reward_extra_infos_dict for key in component_keys):
            print(
                "[DVAO-Reward] Skip dynamic reward aggregation because component keys are missing. "
                f"available_keys={list(reward_extra_infos_dict.keys())}"
            )
            return reward_tensor, reward_extra_infos_dict

        try:
            eps = float(os.environ.get("DVAO_VARIANCE_EPS", "1e-6"))
        except ValueError:
            eps = 1e-6
        try:
            min_variance = float(os.environ.get("DVAO_MIN_VARIANCE", "0.0"))
        except ValueError:
            min_variance = 0.0
        default_weight_caps = {
            "bleu": 0.15,
            "spbleu": 0.15,
            "commet": 0.15,
            "xcomet": 0.15,
            "length": 0.15,
            "language": 0.10,
            "llm": None,
            "type": 0.15,
            "rag_llm": None,
        }

        def _parse_weight_cap(component_name):
            env_name = f"DVAO_MAX_WEIGHT_{component_name.upper()}"
            raw_value = os.environ.get(env_name, None)
            if raw_value is None:
                return default_weight_caps.get(component_name)
            raw_value = str(raw_value).strip()
            if raw_value.lower() in {"", "none", "null", "inf", "infinite", "unlimited"}:
                return None
            try:
                return max(0.0, float(raw_value))
            except ValueError:
                return default_weight_caps.get(component_name)

        def _parse_weight_min(component_name):
            env_name = f"DVAO_MIN_WEIGHT_{component_name.upper()}"
            raw_value = os.environ.get(env_name, None)
            if raw_value is None:
                return 0.0
            try:
                return max(0.0, float(str(raw_value).strip()))
            except ValueError:
                return 0.0

        component_weight_caps = np.asarray(
            [
                np.inf if _parse_weight_cap(component_name) is None else _parse_weight_cap(component_name)
                for component_name in component_names
            ],
            dtype=np.float32,
        )
        component_weight_mins = np.asarray(
            [_parse_weight_min(component_name) for component_name in component_names],
            dtype=np.float32,
        )

        def _apply_weight_caps(weights, available_mask):
            weights = np.asarray(weights, dtype=np.float32).copy()
            available_mask = np.asarray(available_mask, dtype=bool)
            weights = np.where(available_mask, np.maximum(weights, 0.0), 0.0)
            if float(weights.sum()) <= eps:
                return weights

            capped_weights = np.minimum(weights, component_weight_caps)
            residual = 1.0 - float(capped_weights.sum())
            if residual <= eps:
                return capped_weights

            # Redistribute residual only to available components that still have
            # room under their cap. LLM has an infinite cap by default and will
            # absorb the remaining mass when available.
            for _ in range(len(capped_weights) + 1):
                room = np.where(available_mask, component_weight_caps - capped_weights, 0.0)
                eligible = np.isfinite(room) & (room > eps)
                infinite_eligible = available_mask & np.isinf(component_weight_caps)

                if infinite_eligible.any():
                    base = np.where(infinite_eligible, weights, 0.0)
                    if float(base.sum()) <= eps:
                        base = infinite_eligible.astype(np.float32)
                    capped_weights += residual * base / float(base.sum())
                    residual = 0.0
                    break

                if not eligible.any():
                    break

                base = np.where(eligible, weights, 0.0)
                if float(base.sum()) <= eps:
                    base = eligible.astype(np.float32)
                add = residual * base / float(base.sum())
                add = np.minimum(add, room)
                capped_weights += add
                new_residual = 1.0 - float(capped_weights.sum())
                if new_residual >= residual - eps:
                    break
                residual = new_residual
                if residual <= eps:
                    break

            min_weights = np.where(
                available_mask,
                np.minimum(component_weight_mins, component_weight_caps),
                0.0,
            )
            min_sum = float(min_weights.sum())
            if min_sum <= eps:
                return capped_weights
            if min_sum >= 1.0 - eps:
                return min_weights / max(min_sum, eps)

            bounded_weights = np.maximum(capped_weights, min_weights)
            excess = float(bounded_weights.sum()) - 1.0
            if excess > eps:
                reducible = np.where(available_mask, bounded_weights - min_weights, 0.0)
                reducible_sum = float(reducible.sum())
                if reducible_sum > eps:
                    bounded_weights -= excess * reducible / reducible_sum
                else:
                    bounded_weights = min_weights.copy()

            residual = 1.0 - float(bounded_weights.sum())
            if residual > eps:
                room = np.where(available_mask, component_weight_caps - bounded_weights, 0.0)
                eligible = available_mask & ((room > eps) | np.isinf(room))
                if eligible.any():
                    base = np.where(eligible, weights, 0.0)
                    if float(base.sum()) <= eps:
                        base = eligible.astype(np.float32)
                    bounded_weights += residual * base / float(base.sum())

            return bounded_weights

        component_arrays = [
            np.clip(np.asarray(reward_extra_infos_dict[key], dtype=np.float32), 0.0, 1.0)
            for key in component_keys
        ]
        available_arrays = []
        for key in available_keys:
            if key in reward_extra_infos_dict:
                available_arrays.append(np.asarray(reward_extra_infos_dict[key], dtype=np.float32) > 0.5)
            else:
                available_arrays.append(np.ones(reward_tensor.shape[0], dtype=bool))

        static_weights = []
        for key in static_weight_keys:
            if key in reward_extra_infos_dict:
                arr = np.asarray(reward_extra_infos_dict[key], dtype=np.float32)
                value = float(arr[0]) if len(arr) > 0 else 1.0
            else:
                value = 1.0
            static_weights.append(max(value, 0.0))
        static_weights = np.asarray(static_weights, dtype=np.float32)
        if float(static_weights.sum()) <= eps:
            static_weights = np.ones(len(component_keys), dtype=np.float32)

        group_to_indices = defaultdict(list)
        for idx, uid in enumerate(uids):
            group_to_indices[str(uid)].append(idx)

        old_scores = reward_tensor.sum(dim=-1).detach().clone()
        new_scores = old_scores.cpu().numpy().astype(np.float32).copy()
        component_weights = np.zeros((reward_tensor.shape[0], len(component_keys)), dtype=np.float32)
        component_variances = np.zeros((reward_tensor.shape[0], len(component_keys)), dtype=np.float32)

        for _, indices in group_to_indices.items():
            idx_arr = np.asarray(indices, dtype=np.int64)
            variances = np.zeros(len(component_keys), dtype=np.float32)
            group_available = np.zeros(len(component_keys), dtype=bool)

            for comp_idx, (values, available) in enumerate(zip(component_arrays, available_arrays, strict=True)):
                valid = available[idx_arr] & enabled_mask[idx_arr]
                if valid.any():
                    group_available[comp_idx] = True
                if int(valid.sum()) >= 2:
                    variances[comp_idx] = float(np.var(values[idx_arr][valid], ddof=0))

            weighted_variances = np.where(group_available, np.maximum(variances, min_variance) * static_weights, 0.0)
            if float(weighted_variances.sum()) <= eps:
                group_weights = np.where(group_available, static_weights, 0.0)
            else:
                group_weights = weighted_variances
            if float(group_weights.sum()) <= eps:
                group_weights = np.where(group_available, 1.0, 0.0)
            if float(group_weights.sum()) > eps:
                group_weights = group_weights / float(group_weights.sum())
                group_weights = _apply_weight_caps(group_weights, group_available)

            for sample_idx in indices:
                if not enabled_mask[sample_idx]:
                    continue
                sample_available = np.asarray([available[sample_idx] for available in available_arrays], dtype=bool)
                sample_weights = np.where(sample_available, group_weights, 0.0)
                if float(sample_weights.sum()) <= eps:
                    sample_weights = np.where(sample_available, static_weights, 0.0)
                if float(sample_weights.sum()) <= eps:
                    continue
                sample_weights = sample_weights / float(sample_weights.sum())
                sample_weights = _apply_weight_caps(sample_weights, sample_available)
                sample_values = np.asarray([values[sample_idx] for values in component_arrays], dtype=np.float32)
                new_scores[sample_idx] = float(np.sum(sample_weights * sample_values))
                component_weights[sample_idx] = sample_weights.astype(np.float32)
                component_variances[sample_idx] = variances.astype(np.float32)

        type_bonus_added = np.zeros(reward_tensor.shape[0], dtype=np.float32)
        if "type_reward_bonus" in reward_extra_infos_dict:
            try:
                type_bonus = np.asarray(reward_extra_infos_dict["type_reward_bonus"], dtype=np.float32)
                if len(type_bonus) == reward_tensor.shape[0]:
                    if "type_available" in reward_extra_infos_dict:
                        type_bonus_available = (
                            np.asarray(reward_extra_infos_dict["type_available"], dtype=np.float32) > 0.5
                        )
                    else:
                        type_bonus_available = np.ones(reward_tensor.shape[0], dtype=bool)
                    type_bonus_added = np.where(enabled_mask & type_bonus_available, np.maximum(type_bonus, 0.0), 0.0)
                    new_scores += type_bonus_added
            except (TypeError, ValueError):
                type_bonus_added = np.zeros(reward_tensor.shape[0], dtype=np.float32)

        prompt_length = batch.batch["prompts"].size(1)
        response_lengths = batch.batch["attention_mask"][:, prompt_length:].sum(dim=1).long().clamp(min=1)
        reward_positions = response_lengths - 1
        new_scores_t = torch.tensor(new_scores, dtype=old_scores.dtype, device=reward_tensor.device)
        delta = new_scores_t - old_scores
        row_idx = torch.arange(reward_tensor.shape[0], device=reward_tensor.device)
        reward_tensor[row_idx, reward_positions] += delta

        reward_extra_infos_dict["score"] = new_scores.astype(np.float32)
        reward_extra_infos_dict["quality_score"] = new_scores.astype(np.float32)
        reward_extra_infos_dict["dvao_score"] = new_scores.astype(np.float32)
        reward_extra_infos_dict["dvao_base_score_before_batch"] = old_scores.cpu().numpy().astype(np.float32)
        reward_extra_infos_dict["dvao_dynamic_delta"] = delta.detach().cpu().numpy().astype(np.float32)
        reward_extra_infos_dict["type_reward_bonus_applied"] = type_bonus_added.astype(np.float32)
        for comp_idx, component_name in enumerate(component_names):
            reward_extra_infos_dict[f"dvao_{component_name}_weight"] = component_weights[:, comp_idx]
            reward_extra_infos_dict[f"dvao_{component_name}_variance"] = component_variances[:, comp_idx]
            cap = component_weight_caps[comp_idx]
            reward_extra_infos_dict[f"dvao_{component_name}_weight_cap"] = np.full(
                reward_tensor.shape[0],
                -1.0 if np.isinf(cap) else float(cap),
                dtype=np.float32,
            )
            reward_extra_infos_dict[f"dvao_{component_name}_weight_min"] = np.full(
                reward_tensor.shape[0],
                float(component_weight_mins[comp_idx]),
                dtype=np.float32,
            )

        print(
            "[DVAO-Reward] Applied lightweight dynamic aggregation: "
            f"samples={int(enabled_mask.sum())}, groups={len(group_to_indices)}, "
            f"mean_score={float(np.mean(new_scores[enabled_mask])):.6f}"
        )

        return reward_tensor, reward_extra_infos_dict

    def _adjust_must_gt_anchor_scores(self, batch, reward_tensor, reward_extra_infos_dict):
        """Make a must-gt injected reference at least slightly better than its group.

        The per-sample reward function only sees one sample, so the rule:
        "if any rollout in the same group has a higher score, set the injected
        reference score to group_max + margin" must be applied after all rewards
        in the group have been computed.
        """
        marker = reward_extra_infos_dict.get("must_gt_reference_matched")
        uids = batch.non_tensor_batch.get("uid", None)
        if marker is None or uids is None:
            return reward_tensor, reward_extra_infos_dict

        marker_arr = np.asarray(marker)
        if len(marker_arr) != reward_tensor.shape[0] or len(uids) != reward_tensor.shape[0]:
            print(
                "[GT-Anchor-Reward] Skip dynamic anchor score adjustment due to shape mismatch: "
                f"marker_len={len(marker_arr)}, uid_len={len(uids)}, batch={reward_tensor.shape[0]}"
            )
            return reward_tensor, reward_extra_infos_dict

        def _is_marked(value):
            if isinstance(value, str):
                return value.strip().lower() in {"1", "1.0", "true", "yes"}
            try:
                return float(value) > 0.5
            except (TypeError, ValueError):
                return bool(value)

        anchor_mask = np.array([_is_marked(value) for value in marker_arr], dtype=bool)
        if not anchor_mask.any():
            return reward_tensor, reward_extra_infos_dict

        try:
            margin = float(os.environ.get("MUST_GT_DYNAMIC_MARGIN", "0.1"))
        except ValueError:
            margin = 0.1

        scores_before = reward_tensor.sum(dim=-1).detach().clone()
        adjusted_scores = scores_before.clone()
        group_to_indices = defaultdict(list)
        for idx, uid in enumerate(uids):
            group_to_indices[str(uid)].append(idx)

        prompt_length = batch.batch["prompts"].size(1)
        response_lengths = batch.batch["attention_mask"][:, prompt_length:].sum(dim=1).long().clamp(min=1)
        reward_positions = response_lengths - 1

        applied = 0
        anchors = 0
        group_max_for_sample = np.zeros(reward_tensor.shape[0], dtype=np.float32)
        target_score_for_sample = scores_before.cpu().numpy().astype(np.float32).copy()
        delta_for_sample = np.zeros(reward_tensor.shape[0], dtype=np.float32)

        for _, indices in group_to_indices.items():
            group_scores = scores_before[indices]
            group_max = torch.max(group_scores)
            for idx in indices:
                if not anchor_mask[idx]:
                    continue
                anchors += 1
                current = scores_before[idx]
                target = current if current >= group_max else group_max + margin
                delta = target - current
                group_max_for_sample[idx] = float(group_max.item())
                target_score_for_sample[idx] = float(target.item())
                delta_for_sample[idx] = float(delta.item())
                if delta > 0:
                    reward_tensor[idx, reward_positions[idx]] += delta.to(reward_tensor.device)
                    adjusted_scores[idx] = target
                    applied += 1

        if applied > 0 or anchors > 0:
            print(
                "[GT-Anchor-Reward] Dynamic must-gt anchor score adjustment: "
                f"anchors={anchors}, adjusted={applied}, margin={margin}"
            )

        adjusted_scores_np = adjusted_scores.cpu().numpy().astype(np.float32)
        reward_extra_infos_dict["score"] = adjusted_scores_np
        reward_extra_infos_dict["quality_score"] = adjusted_scores_np
        reward_extra_infos_dict["must_gt_dynamic_anchor_applied"] = delta_for_sample > 0
        reward_extra_infos_dict["must_gt_dynamic_anchor_delta"] = delta_for_sample
        reward_extra_infos_dict["must_gt_dynamic_anchor_group_max"] = group_max_for_sample
        reward_extra_infos_dict["must_gt_dynamic_anchor_target_score"] = target_score_for_sample
        reward_extra_infos_dict["must_gt_dynamic_anchor_margin"] = np.full(
            reward_tensor.shape[0], margin, dtype=np.float32
        )

        return reward_tensor, reward_extra_infos_dict

    def _log_reward_step_summary(self, reward_tensor, reward_extra_infos_dict):
        if not _reward_step_summary_enabled():
            return

        scores = reward_tensor.sum(dim=-1).detach().float().cpu().numpy()
        num_samples = int(scores.shape[0])
        if num_samples <= 0:
            return

        def _arr(key):
            if not reward_extra_infos_dict or key not in reward_extra_infos_dict:
                return None
            try:
                return np.asarray(reward_extra_infos_dict[key])
            except Exception:
                return None

        def _flag_sum(key):
            values = _arr(key)
            if values is None:
                return 0
            try:
                return int((values.astype(np.float32) > 0.5).sum())
            except (TypeError, ValueError):
                return int(sum(str(value).strip().lower() in {"1", "1.0", "true", "yes"} for value in values))

        def _mean_available(score_key, available_key):
            scores_arr = _arr(score_key)
            available_arr = _arr(available_key)
            if scores_arr is None or available_arr is None:
                return None
            try:
                scores_f = scores_arr.astype(np.float32)
                mask = available_arr.astype(np.float32) > 0.5
            except (TypeError, ValueError):
                return None
            if not mask.any():
                return None
            return float(np.mean(scores_f[mask]))

        def _fmt_optional(value):
            return "n/a" if value is None else f"{value:.6f}"

        bleu_available = _flag_sum("bleu_available")
        spbleu_triggered = _flag_sum("spbleu_triggered")
        if spbleu_triggered == 0:
            spbleu_triggered = _flag_sum("use_spbleu_component")
        spbleu_available = _flag_sum("spbleu_available")
        commet_available = _flag_sum("commet_available")
        language_available = _flag_sum("language_available")
        length_available = _flag_sum("length_available")
        llm_available = _flag_sum("llm_available")
        type_available = _flag_sum("type_available")
        rag_llm_available = _flag_sum("rag_llm_available")
        language_skipped = 0
        language_skipped_reason = _arr("language_skipped_reason")
        if language_skipped_reason is not None:
            language_skipped = int(sum(bool(str(value).strip()) for value in language_skipped_reason))

        parts = [
            f"[RewardStepSummary] step={getattr(self, 'global_steps', 'unknown')}",
            f"samples={num_samples}",
            f"score_mean={float(np.mean(scores)):.6f}",
            f"score_min={float(np.min(scores)):.6f}",
            f"score_max={float(np.max(scores)):.6f}",
            f"bleu={bleu_available}/{num_samples}",
            f"commet={commet_available}/{num_samples}",
            f"language={language_available}/{num_samples}",
            f"llm={llm_available}/{num_samples}",
            f"type={type_available}/{num_samples}",
            f"rag_llm={rag_llm_available}/{num_samples}",
            f"language_skipped={language_skipped}",
            f"length={length_available}/{num_samples}",
            f"spbleu={spbleu_triggered}/{num_samples}",
            f"short_text={_flag_sum('short_text')}",
            f"short_len_penalty={_flag_sum('short_text_length_penalty_applied')}",
            f"must_gt_input={_flag_sum('must_gt_input_matched')}",
            f"must_gt_ref={_flag_sum('must_gt_reference_matched')}",
            f"must_gt_anchor_adjusted={_flag_sum('must_gt_dynamic_anchor_applied')}",
            f"bleu_mean={_fmt_optional(_mean_available('bleu_score', 'bleu_available'))}",
            f"spbleu_mean={_fmt_optional(_mean_available('spbleu_score', 'spbleu_available'))}",
            f"commet_mean={_fmt_optional(_mean_available('commet_score', 'commet_available'))}",
            f"language_mean={_fmt_optional(_mean_available('language_score', 'language_available'))}",
            f"llm_mean={_fmt_optional(_mean_available('llm_score', 'llm_available'))}",
            f"type_mean={_fmt_optional(_mean_available('type_score', 'type_available'))}",
            f"rag_llm_mean={_fmt_optional(_mean_available('rag_llm_score', 'rag_llm_available'))}",
            f"rag_pattern={_fmt_optional(_mean_available('rag_llm_example_pattern_adherence_score', 'rag_llm_example_pattern_adherence_available'))}",
            f"rag_term={_fmt_optional(_mean_available('rag_llm_terminology_consistency_score', 'rag_llm_terminology_consistency_available'))}",
            f"rag_no_copy={_fmt_optional(_mean_available('rag_llm_no_over_copying_score', 'rag_llm_no_over_copying_available'))}",
            f"rag_sent_fn={_fmt_optional(_mean_available('rag_llm_sentence_function_preservation_score', 'rag_llm_sentence_function_preservation_available'))}",
            f"rag_adequacy={_fmt_optional(_mean_available('rag_llm_example_grounded_adequacy_score', 'rag_llm_example_grounded_adequacy_available'))}",
            f"rag_pairwise={_fmt_optional(_mean_available('rag_llm_example_aware_pairwise_preference_score', 'rag_llm_example_aware_pairwise_preference_available'))}",
            f"type_bonus={_fmt_optional(_mean_available('type_reward_bonus_applied', 'type_available'))}",
            f"length_mean={_fmt_optional(_mean_available('length_score', 'length_available'))}",
        ]

        if "dvao_reward_enabled" in reward_extra_infos_dict:
            parts.extend(
                [
                    f"dvao_enabled={_flag_sum('dvao_reward_enabled')}",
                    f"dvao_commet_w={_fmt_optional(_mean_available('dvao_commet_weight', 'dvao_reward_enabled'))}",
                    f"dvao_language_w={_fmt_optional(_mean_available('dvao_language_weight', 'dvao_reward_enabled'))}",
                    f"dvao_llm_w={_fmt_optional(_mean_available('dvao_llm_weight', 'dvao_reward_enabled'))}",
                    f"dvao_type_w={_fmt_optional(_mean_available('dvao_type_weight', 'dvao_reward_enabled'))}",
                    f"dvao_rag_llm_w={_fmt_optional(_mean_available('dvao_rag_llm_weight', 'dvao_reward_enabled'))}",
                ]
            )

        print(" ".join(parts))

    def _fix_injected_rollout_log_probs(self, batch):
        """For GT-injected samples whose rollout_log_probs were zeroed out,
        copy old_log_probs into rollout_log_probs so the importance ratio
        starts at 1 (no off-policy correction for injected samples)."""
        if "rollout_log_probs" not in batch.batch or "old_log_probs" not in batch.batch:
            return
        zero_mask = (batch.batch["rollout_log_probs"].sum(dim=-1) == 0)
        if zero_mask.any():
            batch.batch["rollout_log_probs"][zero_mask] = batch.batch["old_log_probs"][zero_mask].clone()

    def _compute_reward_colocate(self, batch: DataProto) -> tuple[torch.Tensor, dict[str, Any]] | torch.Tensor:
        """
        compute reward use colocate reward model
        """
        assert self.reward_loop_manager is not None, "RewardLoopManager is None"
        batch_reward = self.reward_loop_manager.compute_rm_score(batch)
        return batch_reward

    def _validate(self, merged: bool = False):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)
        try:
            reward_fn_cfg = self.config.reward.get("custom_reward_function") or {}
            reward_kwargs_cfg = reward_fn_cfg.get("reward_kwargs", {}) or {}
            reward_kwargs = OmegaConf.to_container(reward_kwargs_cfg, resolve=True)
            if not isinstance(reward_kwargs, dict):
                reward_kwargs = {}
            self._llm_validation_remaining = int(reward_kwargs.get("llm_validation_max_samples", 3000))
            self._type_validation_remaining = int(
                reward_kwargs.get(
                    "type_validation_max_samples",
                    reward_kwargs.get("llm_validation_max_samples", 3000),
                )
            )
        except Exception:
            self._llm_validation_remaining = 3000
            self._type_validation_remaining = 3000

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = self.config.actor_rollout_ref.rollout.agent.num_workers
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            if self.use_rm and "rm_scores" not in test_output_gen_batch_padded.batch.keys():
                # for colocate reward models, we need to sleep rollout model
                # to spare GPU memory for reward model
                self.checkpoint_manager.sleep_replicas()
                batch_reward = self._compute_reward_colocate(test_output_gen_batch_padded)
                test_output_gen_batch_padded = test_output_gen_batch_padded.union(batch_reward)
                # wake up rollout model
                # replace with wake_up method once supported
                self.checkpoint_manager.update_weights(self.global_steps)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # Store original inputs
            input_ids = test_batch.batch["prompts"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            # evaluate using reward_function
            reward_tensor, reward_extra_info = extract_reward(test_batch)
            reward_tensor, reward_extra_info = self._adjust_dvao_reward_scores(
                test_batch, reward_tensor, reward_extra_info
            )

            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            for key, values in reward_extra_info.items():
                if key not in reward_extra_infos_dict:
                    reward_extra_infos_dict[key] = []
                if isinstance(values, np.ndarray):
                    reward_extra_infos_dict[key].extend(values.tolist())
                else:
                    reward_extra_infos_dict[key].extend(values if isinstance(values, list) else [values])

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        if merged:
            print("_merge_validation_results validate result will be merged")
            return {
                "data_sources": data_source_lst,
                "sample_uids": sample_uids,
                "sample_turns": sample_turns,
                "reward_extra_infos_dict": reward_extra_infos_dict,
            }
        data_sources = np.concatenate(data_source_lst, axis=0)
        return self._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)

    def _val_metrics_update(self, data_sources, sample_uids, reward_extra_infos_dict, sample_turns):
        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        return metric_dict

    def _merge_validation_results(self, result_a, result_b):
        if result_a is None and result_b is None:
            return {}
        if result_a is None:
            result_a = {"data_sources": [], "sample_uids": [], "sample_turns": [], "reward_extra_infos_dict": {}}
        if result_b is None:
            result_b = {"data_sources": [], "sample_uids": [], "sample_turns": [], "reward_extra_infos_dict": {}}

        if not result_a.get("data_sources") and not result_b.get("data_sources"):
            return {}

        data_sources = np.concatenate(result_a["data_sources"] + result_b["data_sources"], axis=0)
        sample_uids = result_a["sample_uids"] + result_b["sample_uids"]
        sample_turns = result_a["sample_turns"] + result_b["sample_turns"]

        reward_extra_infos_dict = {}
        all_keys = set(result_a["reward_extra_infos_dict"].keys()) | set(result_b["reward_extra_infos_dict"].keys())
        for key in all_keys:
            list_a = result_a["reward_extra_infos_dict"].get(key, [])
            list_b = result_b["reward_extra_infos_dict"].get(key, [])
            reward_extra_infos_dict[key] = list_a + list_b

        return self._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        actor_role = Role.ActorRolloutRef if Role.ActorRolloutRef in self.role_worker_mapping else Role.ActorRollout
        if self.hybrid_engine:
            actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[actor_role],
                config=self.config.actor_rollout_ref,
                role=str(actor_role),
            )
            self.resource_pool_to_cls[actor_rollout_resource_pool][str(actor_role)] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)

            from verl.workers.config import CriticConfig

            critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)

            if self.use_legacy_worker_impl == "disable":
                # convert critic_cfg into TrainingWorkerConfig
                from verl.workers.engine_workers import TrainingWorkerConfig

                orig_critic_cfg = critic_cfg
                if orig_critic_cfg.strategy == "fsdp":
                    engine_config: FSDPEngineConfig = orig_critic_cfg.model.fsdp_config
                    engine_config.infer_max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
                    engine_config.max_token_len_per_gpu = critic_cfg.ppo_max_token_len_per_gpu
                else:
                    raise NotImplementedError(f"Unknown strategy {orig_critic_cfg.strategy=}")

                critic_cfg = TrainingWorkerConfig(
                    model_type="value_model",
                    model_config=orig_critic_cfg.model_config,
                    engine_config=engine_config,
                    optimizer_config=orig_critic_cfg.optim,
                    checkpoint_config=orig_critic_cfg.checkpoint,
                )

            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy and Role.RefPolicy in self.role_worker_mapping:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role=str(Role.RefPolicy),
            )
            self.resource_pool_to_cls[resource_pool][str(Role.RefPolicy)] = ref_policy_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            if not class_dict:
                continue
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            if self.use_legacy_worker_impl == "disable":
                self.critic_wg.reset()
                # assign critic loss
                from functools import partial

                from verl.workers.utils.losses import value_loss

                value_loss_ = partial(value_loss, config=orig_critic_cfg)
                self.critic_wg.set_loss_fn(value_loss_)
            else:
                self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            if str(Role.RefPolicy) in all_wg:
                self.ref_policy_wg = all_wg[str(Role.RefPolicy)]
                self.ref_policy_wg.init_model()
            else:
                # Model engine: ActorRolloutRefWorker
                assert str(Role.ActorRolloutRef) in all_wg, f"{all_wg.keys()=}"
                self.ref_policy_wg = all_wg[str(Role.ActorRolloutRef)]

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()

        if self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg

        # create reward loop manager
        from verl.experimental.reward_loop import RewardLoopManager

        # initalize reward loop manager
        # reward model (colocate or standalone): get resource_pool
        # no reward model: resource_pool = None
        resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel) if self.use_rm else None
        self.reward_loop_manager = RewardLoopManager(
            config=self.config,
            rm_resource_pool=resource_pool,
        )

        # create async rollout manager and request scheduler
        # Note: mode is always "async" since sync mode is deprecated
        self.async_rollout_mode = True

        # Support custom AgentLoopManager via config
        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            AgentLoopManager = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            from verl.experimental.agent_loop import AgentLoopManager

        # infrastructure overview: https://verl.readthedocs.io/en/latest/advance/reward_loop.html#architecture-design
        # agent_reward_loop: streaming reward computation with actor rollout
        # two conditions satisfied: (1) no reward model, or (2) reward model with extra resource pool
        enable_agent_reward_loop = not self.use_rm or self.config.reward.reward_model.enable_resource_pool

        # if enable_agent_reward_loop, we directly pass reward_loop_workers to agent loop manager
        # to stream reward computation with actor rollout
        reward_loop_worker_handles = self.reward_loop_manager.reward_loop_workers if enable_agent_reward_loop else None
        self.async_rollout_manager = AgentLoopManager.create(
            config=self.config,
            worker_group=self.actor_rollout_wg,
            rollout_resource_pool=actor_rollout_resource_pool,
            reward_loop_worker_handles=reward_loop_worker_handles,
        )
        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        self.checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            trainer=self.actor_rollout_wg,
            replicas=self.async_rollout_manager.rollout_replicas,
        )

        # sleep all replicas to load checkpoint
        self.checkpoint_manager.sleep_replicas()

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic)
                )
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        if (
            hasattr(self.config.actor_rollout_ref.actor.checkpoint, "async_save")
            and self.config.actor_rollout_ref.actor.checkpoint.async_save
        ) or (
            "async_save" in self.config.actor_rollout_ref.actor.checkpoint
            and self.config.actor_rollout_ref.actor.checkpoint["async_save"]
        ):
            print("skip write latest_checkpointed_iteration.txt when async_save is True")
            return
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, str(Role.Critic))
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_critic:
                self.critic_wg.start_profile(profile_step=self.global_steps)

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()

    def _get_dp_size(self, worker_group, role: str) -> int:
        """Get data parallel size from worker group dispatch info.

        This method retrieves the data parallel size by querying the dispatch info
        for the specified role. The dispatch info is cached for subsequent calls.

        Args:
            worker_group: The worker group to query dispatch info from.
            role: The role name (e.g., "actor", "critic") to get DP size for.

        Returns:
            The data parallel size (number of DP ranks).
        """
        if role not in worker_group._dispatch_info:
            dp_rank_mapping = worker_group._query_dispatch_info(role)
            worker_group._dispatch_info[role] = dp_rank_mapping
        else:
            dp_rank_mapping = worker_group._dispatch_info[role]
        return max(dp_rank_mapping) + 1

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        """Reorder the data on single controller such that each dp rank gets similar total tokens.

        When use_prefix_grouper is enabled, uses group-level balancing to keep samples with
        the same uid together on the same rank for prefix sharing optimization.
        """
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1)  # (train_batch_size,)
        workload_lst = calculate_workload(global_seqlen_lst)
        # Get dp_size from dispatch info to correctly balance across data parallel ranks
        # Note: world_size may include tensor/pipeline parallel dimensions, but we only want DP
        dp_size = self._get_dp_size(self.actor_rollout_wg, "actor")

        # Use group-level balancing for PrefixGrouper to keep same-uid samples together
        if getattr(self, "use_prefix_grouper", False) and "uid" in batch.non_tensor_batch:
            from verl.utils.seqlen_balancing import get_group_balanced_partitions

            uid_list = list(batch.non_tensor_batch["uid"])
            seqlen_list = global_seqlen_lst.tolist()

            # Count number of uid groups
            num_groups = len(set(uid_list))

            if num_groups % dp_size != 0:
                raise ValueError(
                    f"PrefixGrouper with balance_batch requires num_uid_groups ({num_groups}) "
                    f"% dp_size ({dp_size}) == 0. "
                    f"This ensures each rank gets equal number of groups. "
                    f"Current batch_size={batch_size}, adjust batch_size to be a multiple of "
                    f"dp_size * rollout.n."
                )

            global_partition_lst = get_group_balanced_partitions(
                seqlen_list=seqlen_list,
                uid_list=uid_list,
                k_partitions=dp_size,
            )

        elif keep_minibatch:
            # Decouple the DP balancing and mini-batching.
            minibatch_size = self.config.actor_rollout_ref.actor.get("ppo_mini_batch_size")
            minibatch_num = len(workload_lst) // minibatch_size
            global_partition_lst = [[] for _ in range(dp_size)]
            for i in range(minibatch_num):
                rearrange_minibatch_lst = get_seqlen_balanced_partitions(
                    workload_lst[i * minibatch_size : (i + 1) * minibatch_size],
                    k_partitions=dp_size,
                    equal_size=True,
                )
                for j, part in enumerate(rearrange_minibatch_lst):
                    global_partition_lst[j].extend([x + minibatch_size * i for x in part])
        else:
            global_partition_lst = get_seqlen_balanced_partitions(workload_lst, k_partitions=dp_size, equal_size=True)
        # Place smaller micro-batches at both ends to reduce the bubbles in pipeline parallel.
        # Skip reordering within partitions for PrefixGrouper to maintain uid grouping
        if not getattr(self, "use_prefix_grouper", False):
            for idx, partition in enumerate(global_partition_lst):
                partition.sort(key=lambda x: (workload_lst[x], x))
                ordered_partition = partition[::2] + partition[1::2][::-1]
                global_partition_lst[idx] = ordered_partition

        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst.tolist(), partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def _compute_values(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            tu.assign_non_tensor(batch_td, compute_loss=False)
            output = self.critic_wg.infer_batch(batch_td)
            output = output.get()
            values = tu.get(output, "values")
            values = no_padding_2_padding(values, batch_td)
            values = tu.get_tensordict({"values": values.float()})
            values = DataProto.from_tensordict(values)
        else:
            values = self.critic_wg.compute_values(batch)
        return values

    def _compute_ref_log_prob(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            # step 1: convert dataproto to tensordict.
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            metadata = {"calculate_entropy": False, "compute_loss": False}
            if self.ref_in_actor:
                metadata["no_lora_adapter"] = True
            tu.assign_non_tensor(batch_td, **metadata)
            if self.ref_in_actor:
                output = self.actor_rollout_wg.compute_log_prob(batch_td)
            else:
                output = self.ref_policy_wg.compute_ref_log_prob(batch_td)
            # gather output
            log_probs = tu.get(output, "log_probs")
            # step 4. No padding to padding
            log_probs = no_padding_2_padding(log_probs, batch_td)
            # step 5: rebuild a tensordict and convert to dataproto
            ref_log_prob = tu.get_tensordict({"ref_log_prob": log_probs.float()})
            ref_log_prob = DataProto.from_tensordict(ref_log_prob)
        else:
            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)

        return ref_log_prob

    def _compute_old_log_prob(self, batch: DataProto):
        if self.use_legacy_worker_impl == "disable":
            # TODO: remove step 1, 2, 4 after we make the whole training tensordict and padding free
            # step 1: convert dataproto to tensordict.
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            tu.assign_non_tensor(batch_td, calculate_entropy=True, compute_loss=False)
            output = self.actor_rollout_wg.compute_log_prob(batch_td)
            # gather output
            entropy = tu.get(output, "entropy")
            log_probs = tu.get(output, "log_probs")
            routed_experts = tu.get(output, "routed_experts")
            old_log_prob_mfu = tu.get(output, "metrics")["mfu"]
            # step 4. No padding to padding
            entropy = no_padding_2_padding(entropy, batch_td)
            log_probs = no_padding_2_padding(log_probs, batch_td)
            # step 5: rebuild a tensordict and convert to dataproto
            if routed_experts is not None:
                old_log_prob = tu.get_tensordict(
                    {"old_log_probs": log_probs.float(), "entropys": entropy.float(), "routed_experts": routed_experts}
                )
            else:
                old_log_prob = tu.get_tensordict({"old_log_probs": log_probs.float(), "entropys": entropy.float()})
            old_log_prob = DataProto.from_tensordict(old_log_prob)
        else:
            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
            old_log_prob_mfu = 0
        return old_log_prob, old_log_prob_mfu

    def _update_actor(self, batch: DataProto) -> DataProto:
        rollout_config = self.config.actor_rollout_ref.rollout
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        # TODO: Make "temperature" single source of truth from generation.
        batch.meta_info["temperature"] = rollout_config.temperature
        # update actor
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to no-padding
            batch_td = left_right_2_no_padding(batch_td)
            calculate_entropy = self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
            ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
            ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
            ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
            seed = self.config.actor_rollout_ref.actor.data_loader_seed
            shuffle = self.config.actor_rollout_ref.actor.shuffle
            tu.assign_non_tensor(
                batch_td,
                calculate_entropy=calculate_entropy,
                global_batch_size=ppo_mini_batch_size,
                mini_batch_size=ppo_mini_batch_size,
                epochs=ppo_epochs,
                seed=seed,
                dataloader_kwargs={"shuffle": shuffle},
            )

            actor_output = self.actor_rollout_wg.update_actor(batch_td)
            actor_output = tu.get(actor_output, "metrics")
            actor_output = rename_dict(actor_output, "actor/")
            # modify key name
            actor_output["perf/mfu/actor"] = actor_output.pop("actor/mfu")
            actor_output = DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})
        else:
            actor_output = self.actor_rollout_wg.update_actor(batch)

        return actor_output

    def _update_critic(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to no-padding
            batch_td = left_right_2_no_padding(batch_td)
            ppo_mini_batch_size = self.config.critic.ppo_mini_batch_size
            ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
            ppo_epochs = self.config.critic.ppo_epochs
            seed = self.config.critic.data_loader_seed
            shuffle = self.config.critic.shuffle
            tu.assign_non_tensor(
                batch_td,
                global_batch_size=ppo_mini_batch_size,
                mini_batch_size=ppo_mini_batch_size,
                epochs=ppo_epochs,
                seed=seed,
                dataloader_kwargs={"shuffle": shuffle},
            )

            output = self.critic_wg.train_mini_batch(batch_td)
            output = output.get()
            output = tu.get(output, "metrics")
            output = rename_dict(output, "critic/")
            # modify key name
            output["perf/mfu/critic"] = output.pop("critic/mfu")
            critic_output = DataProto.from_single_dict(data={}, meta_info={"metrics": output})
        else:
            critic_output = self.critic_wg.update_critic(batch)
        return critic_output

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)

        current_epoch = self.global_steps // len(self.train_dataloader)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.async_rollout_manager)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                gen_batch = self._get_gen_batch(batch)

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                rollout_config = self.config.actor_rollout_ref.rollout
                rollout_sampling_strategy = str(rollout_config.get("sampling_strategy", "native")).lower()
                use_beam_search_rollout = rollout_sampling_strategy in {"beam_search", "beam-search", "beam"}
                if use_beam_search_rollout:
                    gen_batch_output = gen_batch
                    gen_batch_output.meta_info["rollout_sampling_strategy"] = "beam_search"
                    gen_batch_output.meta_info["beam_search_num_return_sequences"] = rollout_config.n
                else:
                    gen_batch_output = gen_batch.repeat(
                        repeat_times=rollout_config.n, interleave=True
                    )

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        if curr_step_profile:
                            self.async_rollout_manager.start_profile()
                        gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)
                        self.checkpoint_manager.sleep_replicas()
                        if curr_step_profile:
                            self.async_rollout_manager.stop_profile()

                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with marked_timer("gen_max", timing_raw, color="purple"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            if curr_step_profile:
                                self.async_rollout_manager.start_profile()
                            gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                            self.checkpoint_manager.sleep_replicas()
                            if curr_step_profile:
                                self.async_rollout_manager.stop_profile()
                            batch = batch.union(gen_baseline_output)
                            # compute reward model score on batch
                            rm_scores = None
                            if self.use_rm and "rm_scores" not in batch.batch.keys():
                                batch_reward = self._compute_reward_colocate(batch)
                                batch = batch.union(batch_reward)

                            # Compute or extract reward for REMAX baseline
                            reward_baseline_tensor = batch.batch["rm_scores"].sum(dim=-1)

                            keys_to_pop = set(gen_baseline_output.batch.keys())
                            if rm_scores is not None:
                                keys_to_pop.update(rm_scores.batch.keys())
                            batch.pop(batch_keys=list(keys_to_pop))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del rm_scores, gen_baseline_batch, gen_baseline_output
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    batch = self._inject_ground_truth_for_duplicate_groups(batch)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    # get images_seqlens
                    images_seqlens_all = []
                    for multi_modal_input in batch.non_tensor_batch["multi_modal_inputs"]:
                        if "image_grid_thw" not in multi_modal_input.keys():
                            continue
                        images_seqlens_all.extend(multi_modal_input["images_seqlens"].tolist())
                    batch.meta_info["images_seqlens"] = images_seqlens_all
                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            batch_reward = self._compute_reward_colocate(batch)
                            batch = batch.union(batch_reward)

                        # extract reward_tensor and reward_extra_infos_dict for training
                        reward_tensor, reward_extra_infos_dict = extract_reward(batch)
                        reward_tensor, reward_extra_infos_dict = self._adjust_dvao_reward_scores(
                            batch, reward_tensor, reward_extra_infos_dict
                        )
                        reward_tensor, reward_extra_infos_dict = self._adjust_must_gt_anchor_scores(
                            batch, reward_tensor, reward_extra_infos_dict
                        )
                        self._log_reward_step_summary(reward_tensor, reward_extra_infos_dict)

                    # Operating Mode Selection:
                    # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
                    # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
                    #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                        from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

                        apply_bypass_mode(
                            batch=batch,
                            rollout_corr_config=rollout_corr_config,
                            policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                        )
                    else:  # Recompute old_log_probs
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            actor_config = self.config.actor_rollout_ref.actor
                            entropy_agg = agg_loss(
                                loss_mat=entropys,
                                loss_mask=response_masks,
                                loss_agg_mode=actor_config.loss_agg_mode,
                                loss_scale_factor=actor_config.loss_scale_factor,
                            )
                            old_log_prob_metrics = {
                                "actor/entropy": entropy_agg.detach().item(),
                                "perf/mfu/actor_infer": old_log_prob_mfu,
                            }
                            metrics.update(old_log_prob_metrics)
                            old_log_prob.batch.pop("entropys")
                            if "routed_experts" in batch.batch and "routed_experts" in old_log_prob.batch:
                                raise ValueError(
                                    "Detected conflicting router replay configuration: "
                                    "router_replay.mode='R2' and enable_rollout_routing_replay=True "
                                    "cannot be enabled simultaneously. "
                                    "The enable_rollout_routing_replay option is only used in R3 mode; "
                                    "it should not be set when using R2 mode."
                                )
                            batch = batch.union(old_log_prob)
                            if "rollout_log_probs" in batch.batch.keys():
                                # TODO: we may want to add diff of probs too.
                                from verl.utils.debug.metrics import calculate_debug_metrics

                                metrics.update(calculate_debug_metrics(batch))

                    assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'

                    self._fix_injected_rollout_log_probs(batch)

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            ref_log_prob = self._compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self._compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute rollout correction: IS weights, rejection sampling, and metrics
                        # Only runs in decoupled mode (computes once per batch using stable π_old)
                        # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
                        if (
                            rollout_corr_config is not None
                            and "rollout_log_probs" in batch.batch
                            and not bypass_recomputing_logprobs  # Only in decoupled mode
                        ):
                            from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                            # Compute IS weights, apply rejection sampling, compute metrics
                            batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                            # IS and off-policy metrics already have rollout_corr/ prefix
                            metrics.update(is_metrics)

                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self._update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self._update_actor(batch)

                        # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                        esi_close_to_expiration = should_save_ckpt_esi(
                            max_steps_duration=self.max_steps_duration,
                            redundant_time=self.config.trainer.esi_redundant_time,
                        )
                        # Check if the conditions for saving a checkpoint are met.
                        # The conditions include a mandatory condition (1) and
                        # one of the following optional conditions (2/3/4):
                        # 1. The save frequency is set to a positive value.
                        # 2. It's the last training step.
                        # 3. The current step number is a multiple of the save frequency.
                        # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                        if self.config.trainer.save_freq > 0 and (
                            is_last_step
                            or self.global_steps % self.config.trainer.save_freq == 0
                            or esi_close_to_expiration
                        ):
                            if esi_close_to_expiration:
                                print("Force saving checkpoint: ESI instance expiration approaching.")
                            with marked_timer("save_checkpoint", timing_raw, color="green"):
                                self._save_checkpoint()

                        # update weights from trainer to rollout
                        with marked_timer("update_weights", timing_raw, color="red"):
                            self.checkpoint_manager.update_weights(self.global_steps)

                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                # GDPO per-component reward metrics
                gdpo_reward_keys = self.config.algorithm.get("gdpo_reward_keys", None)
                if gdpo_reward_keys and self.config.algorithm.adv_estimator in ("gdpo", AdvantageEstimator.GDPO):
                    for key in gdpo_reward_keys:
                        if key in batch.non_tensor_batch:
                            vals = np.asarray(batch.non_tensor_batch[key], dtype=np.float32)
                            metrics[f"gdpo/{key}/mean"] = float(np.mean(vals))
                            metrics[f"gdpo/{key}/std"] = float(np.std(vals))
                            metrics[f"gdpo/{key}/max"] = float(np.max(vals))
                            metrics[f"gdpo/{key}/min"] = float(np.min(vals))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                # compute variance proxy metrics
                gradient_norm = metrics.get("actor/grad_norm", None)
                metrics.update(compute_variance_proxy_metrics(batch=batch, gradient_norm=gradient_norm))
                # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)

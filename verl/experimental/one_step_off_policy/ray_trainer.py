# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
# Copyright 2025 Meituan Ltd. and/or its affiliates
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
This trainer supports model-agonistic model initialization with huggingface
"""

import asyncio
import uuid
from pprint import pprint
from typing import Optional

import numpy as np
import ray
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from verl import DataProto
from verl.experimental.separation.ray_trainer import SeparateRayPPOTrainer
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.ray_trainer import (
    ResourcePoolManager,
    _is_must_gt_extra_info,
    _reward_verbose_log,
    _short_log_text,
    compute_response_mask,
)
from verl.trainer.ppo.reward import extract_reward
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.debug import marked_timer
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.tracking import ValidationGenerationsLogger


class OneStepOffRayTrainer(SeparateRayPPOTrainer):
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
        assert not self.hybrid_engine

        # Skip rollout worker mapping and let agentloop create it.
        role_worker_mapping.pop(Role.Rollout, None)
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

        # ==================== SeparateRayPPOTrainer config ====================

        self.global_steps = 0
        self.epoch = 0
        self.max_steps_duration = 0
        self.progress_bar = None
        self.logger = None
        self.is_last_step = False
        self.prev_step_profile = False
        self.curr_step_profile = False
        self.next_step_profile = False
        self.last_val_metrics = {}
        self.metrics = {}
        self.timing_raw = {}
        # reward message
        self.future_reward = None
        self.reward_tensor = None
        self.reward_extra_infos_dict = {}

    def _create_actor_rollout_classes(self):
        for role in [Role.Actor]:
            resource_pool = self.resource_pool_manager.get_resource_pool(role)
            role_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[role],
                config=self.config.actor_rollout_ref,
                role=str(role),
            )
            self.resource_pool_to_cls[resource_pool][str(role)] = role_cls

    def _init_models(self):
        if self.use_critic:
            self.critic_wg = self.all_wg[str(Role.Critic)]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wgs = [self.all_wg[name] for name in getattr(self, "ref_policy_wg_names", [str(Role.RefPolicy)])]
            self.ref_policy_wg = self.ref_policy_wgs[0]
            for ref_policy_wg in self.ref_policy_wgs:
                ref_policy_wg.init_model()

        self.rm_wg = None
        if self.use_rm:
            self.rm_wg = self.all_wg[str(Role.RewardModel)]
            self.rm_wg.init_model()

        self.actor_wg = self.all_wg[str(Role.Actor)]
        self.actor_wg.init_model()
        self.actor_rollout_wg = self.actor_wg

    def _init_async_rollout_manager(self):
        # infrastructure overview: https://verl.readthedocs.io/en/latest/advance/reward_loop.html#architecture-design
        # agent_reward_loop: streaming reward computation with actor rollout
        # two conditions satisfied: (1) no reward model, or (2) reward model with extra resource pool
        enable_agent_reward_loop = not self.use_rm or self.config.reward.reward_model.enable_resource_pool

        # if enable_agent_reward_loop, we directly pass reward_loop_workers to agent loop manager
        # to stream reward computation with actor rollout
        reward_loop_worker_handles = self.reward_loop_manager.reward_loop_workers if enable_agent_reward_loop else None

        # create async rollout manager and request scheduler
        assert self.config.actor_rollout_ref.rollout.mode == "async"
        from verl.experimental.agent_loop import AgentLoopManager

        self.async_rollout_mode = True
        rollout_required_resource = None
        rollout_follow_trainer = OmegaConf.select(
            self.config, "resource_pool_affinity.rollout_follow_trainer_pool", default=False
        )
        if str(rollout_follow_trainer).strip().lower() in {"1", "true", "yes", "y", "on"}:
            rollout_required_resource = getattr(
                self.resource_pool_manager, "selected_affinity_resources", {}
            ).get("trainer_pool")
            if rollout_required_resource:
                print(
                    f"[RolloutAffinity] standalone rollout will prefer trainer_pool host: "
                    f"{rollout_required_resource}",
                    flush=True,
                )
            else:
                print(
                    "[RolloutAffinity] trainer_pool did not select a physical host; rollout uses default Ray placement.",
                    flush=True,
                )

        rollout_affinity_strict = OmegaConf.select(
            self.config, "resource_pool_affinity.rollout_strict", default=False
        )
        rollout_affinity_strict = str(rollout_affinity_strict).strip().lower() in {"1", "true", "yes", "y", "on"}
        self.async_rollout_manager = AgentLoopManager.create(
            config=self.config,
            reward_loop_worker_handles=reward_loop_worker_handles,
            standalone_rollout_required_resource=rollout_required_resource,
            standalone_rollout_required_resource_strict=rollout_affinity_strict,
        )

    def _create_continuous_iterator(self):
        """
        Create a continuous data iterator across epoch
        """
        for epoch in range(self.config.trainer.total_epochs):
            iterator = iter(self.train_dataloader)
            for batch_dict in iterator:
                yield epoch, batch_dict

    def _inject_ground_truth_for_duplicate_groups(self, batch):
        """When all n rollout responses in a GRPO group are identical,
        replace the last one with the tokenized ground_truth to provide
        a contrastive learning signal."""
        n = self.config.actor_rollout_ref.rollout.n
        if n <= 1:
            return batch

        bsz = batch.batch["responses"].shape[0]
        gt_injected_mask = np.zeros(bsz, dtype=bool)
        num_groups = bsz // n
        max_response_length = batch.batch["responses"].shape[1]
        max_prompt_length = batch.batch["prompts"].shape[1]
        device = batch.batch["responses"].device

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id

        eos_token_id = self.tokenizer.eos_token_id

        injected_count = 0
        duplicate_injected_count = 0
        must_gt_injected_count = 0
        force_must_gt_input = OmegaConf.select(
            self.config, "gt_injection.force_must_gt_input", default=True
        )
        force_must_gt_input = str(force_must_gt_input).strip().lower() in {"1", "true", "yes", "y", "on"}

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
            if not all_same and not must_gt_input:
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
            gt_response = torch.tensor(gt_padded, dtype=batch.batch["responses"].dtype, device=device)

            replace_idx = end_idx - 1

            batch.batch["responses"][replace_idx] = gt_response

            prompt_tokens = batch.batch["prompts"][replace_idx]
            batch.batch["input_ids"][replace_idx] = torch.cat([prompt_tokens, gt_response])

            prompt_mask = batch.batch["attention_mask"][replace_idx, :max_prompt_length]
            response_mask = torch.zeros(max_response_length, dtype=prompt_mask.dtype, device=device)
            response_mask[:gt_len] = 1
            batch.batch["attention_mask"][replace_idx] = torch.cat([prompt_mask, response_mask])
            if "response_mask" in batch.batch.keys():
                batch.batch["response_mask"][replace_idx] = response_mask

            pos_ids = batch.batch["position_ids"][replace_idx]
            if pos_ids.dim() == 1:
                new_attn = batch.batch["attention_mask"][replace_idx]
                batch.batch["position_ids"][replace_idx] = torch.cumsum(new_attn, dim=-1) - 1
                batch.batch["position_ids"][replace_idx][new_attn == 0] = 0

            if "rollout_log_probs" in batch.batch:
                batch.batch["rollout_log_probs"][replace_idx] = 0.0

            gt_injected_mask[replace_idx] = True
            injected_count += 1
            if all_same:
                duplicate_injected_count += 1
            if must_gt_input:
                must_gt_injected_count += 1
                if _reward_verbose_log():
                    src_text_for_log = ""
                    if isinstance(extra_info[start_idx], dict):
                        src_text_for_log = extra_info[start_idx].get("src_text", "")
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

        batch.non_tensor_batch["gt_injected"] = gt_injected_mask

        if injected_count > 0:
            print(f"[GT-Inject] Replaced last response with ground_truth in "
                f"{injected_count}/{num_groups} groups "
                f"(duplicate={duplicate_injected_count}, must_gt={must_gt_injected_count})")
        if must_gt_injected_count > 0:
            print(f"[GT-Inject] must_gt_input_data forced ground_truth replacement in "
                f"{must_gt_injected_count}/{num_groups} groups")

        return batch

    def _get_gt_injected_indices(self, batch):
        gt_injected_mask = batch.non_tensor_batch.get("gt_injected", None)
        if gt_injected_mask is None:
            return np.array([], dtype=np.int64)
        gt_injected_mask = np.asarray(gt_injected_mask, dtype=bool)
        return np.nonzero(gt_injected_mask)[0].astype(np.int64)

    def _refresh_injected_rewards(self, batch):
        """Recompute rewards for responses replaced by GT injection.

        In agent-loop rollout mode, rm_scores are computed inside AgentLoop
        before this trainer injects ground_truth. Without refreshing here,
        the injected response would keep the original bad response's reward.
        """
        injected_indices = self._get_gt_injected_indices(batch)
        if len(injected_indices) == 0:
            return batch

        if self.reward_loop_manager is None:
            print(
                "[GT-Inject][WARNING] Found GT-injected samples, but reward_loop_manager is unavailable; "
                "their rewards were not recomputed."
            )
            return batch

        reward_worker_count = len(getattr(self.reward_loop_manager, "reward_loop_workers", []) or [])
        if reward_worker_count > 1 and len(injected_indices) % reward_worker_count != 0:
            print(
                "[GT-Inject] Injected sample count is not divisible by reward workers; "
                "recomputing full-batch rewards and refreshing injected rows only."
            )
            reward_input = batch
            reward_output_indices = injected_indices
        else:
            reward_input = batch[injected_indices]
            reward_output_indices = np.arange(len(injected_indices), dtype=np.int64)

        injected_reward = self.reward_loop_manager.compute_rm_score(reward_input)
        if "rm_scores" not in injected_reward.batch.keys():
            print(
                "[GT-Inject][WARNING] Reward recomputation did not return rm_scores; "
                "GT-injected rewards were not refreshed."
            )
            return batch

        if "rm_scores" not in batch.batch.keys():
            batch.batch["rm_scores"] = torch.zeros_like(batch.batch["responses"], dtype=torch.float32)

        target_device = batch.batch["rm_scores"].device
        target_dtype = batch.batch["rm_scores"].dtype
        index_tensor = torch.as_tensor(injected_indices, dtype=torch.long, device=target_device)
        reward_output_index_tensor = torch.as_tensor(
            reward_output_indices, dtype=torch.long, device=injected_reward.batch["rm_scores"].device
        )
        batch.batch["rm_scores"][index_tensor] = injected_reward.batch["rm_scores"][reward_output_index_tensor].to(
            device=target_device, dtype=target_dtype
        )

        reward_extra_keys = list(batch.meta_info.get("reward_extra_keys", []))
        new_reward_extra_keys = list(injected_reward.meta_info.get("reward_extra_keys", []))
        for key in new_reward_extra_keys:
            if key not in reward_extra_keys:
                reward_extra_keys.append(key)
        if reward_extra_keys:
            batch.meta_info["reward_extra_keys"] = reward_extra_keys

        for key, injected_values in injected_reward.non_tensor_batch.items():
            full_values = batch.non_tensor_batch.get(key, None)
            if full_values is None or len(full_values) != len(batch):
                full_values = np.empty(len(batch), dtype=object)
                full_values[:] = None
            else:
                full_values = full_values.copy()
            full_values[injected_indices] = injected_values[reward_output_indices]
            batch.non_tensor_batch[key] = full_values

        print(f"[GT-Inject] Refreshed rewards for {len(injected_indices)} injected samples")
        return batch

    def _refresh_injected_log_probs(self, batch):
        """Recompute log_probs for GT-injected samples and align rollout_log_probs.

        The rollout server never generated the injected GT response, so its
        rollout_log_probs are synthetic. Recomputing the actor log_probs here
        and copying them into rollout_log_probs makes the importance ratio
        well-defined for those rows, including rollout-correction bypass mode.
        """
        if "rollout_log_probs" not in batch.batch or "old_log_probs" not in batch.batch:
            return batch

        injected_indices = self._get_gt_injected_indices(batch)
        if len(injected_indices) == 0:
            return batch

        target_device = batch.batch["old_log_probs"].device
        target_dtype = batch.batch["old_log_probs"].dtype
        index_tensor = torch.as_tensor(injected_indices, dtype=torch.long, device=target_device)

        old_log_probs = batch.batch["old_log_probs"][index_tensor].clone()
        need_recompute = (old_log_probs.sum(dim=-1) == 0).any().item()
        if need_recompute:
            full_old_log_prob, _ = self._compute_old_log_prob(batch)
            if "old_log_probs" not in full_old_log_prob.batch.keys():
                print(
                    "[GT-Inject][WARNING] Could not recompute old_log_probs for injected samples; "
                    "rollout_log_probs were not refreshed."
                )
                return batch
            source_index_tensor = torch.as_tensor(
                injected_indices, dtype=torch.long, device=full_old_log_prob.batch["old_log_probs"].device
            )
            old_log_probs = full_old_log_prob.batch["old_log_probs"][source_index_tensor].clone()

        old_log_probs = old_log_probs.to(device=target_device, dtype=target_dtype)
        batch.batch["old_log_probs"][index_tensor] = old_log_probs
        batch.batch["rollout_log_probs"][index_tensor] = old_log_probs.clone()
        print(f"[GT-Inject] Refreshed rollout/old log_probs for {len(injected_indices)} injected samples")
        return batch

    def _fix_injected_rollout_log_probs(self, batch):
        return self._refresh_injected_log_probs(batch)

    def _fit_compute_reward(self, batch: DataProto) -> DataProto:
        timing_raw = self.timing_raw
        with marked_timer("reward", timing_raw, color="yellow"):
            # compute reward model score
            if self.use_rm and "rm_scores" not in batch.batch.keys():
                batch_reward = self._compute_reward_colocate(batch)
                batch = batch.union(batch_reward)

            batch = self._refresh_injected_rewards(batch)

            # Compute or extract reward_tensor and reward_extra_infos_dict for training
            reward_tensor, reward_extra_infos_dict = extract_reward(batch)
            reward_tensor, reward_extra_infos_dict = self._adjust_dvao_reward_scores(
                batch, reward_tensor, reward_extra_infos_dict
            )
            reward_tensor, reward_extra_infos_dict = self._adjust_must_gt_anchor_scores(
                batch, reward_tensor, reward_extra_infos_dict
            )
            self._log_reward_step_summary(reward_tensor, reward_extra_infos_dict)
            self.reward_tensor = reward_tensor
            self.reward_extra_infos_dict = reward_extra_infos_dict
        return batch


    async def _async_gen_next_batch(self, continuous_iterator):
        """
        Call parameter synchronization and asynchronous sequence generation.
        """
        try:
            epoch, batch_dict = next(continuous_iterator)
        except StopIteration:
            return None
        except Exception as e:
            print(f"Error in async_gen_next_batch: {e}")
            return None

        metrics = {}
        timing_raw = {}

        # Create the initial batch from the data loader
        batch = DataProto.from_single_dict(batch_dict)

        # add uid to batch
        batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)

        gen_batch = self._get_gen_batch(batch)

        # pass global_steps to trace
        gen_batch.meta_info["global_steps"] = self.global_steps
        gen_batch_output = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)

        # async generation
        with marked_timer("generate_async", timing_raw, color="purple"):
            gen_batch_output = await self.async_rollout_manager.generate_sequences(gen_batch_output)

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

        # Launch individual reward computations as each generation completes
        future_reward = None

        # Return the original, now-modified `batch` and the `future_reward`
        return metrics, timing_raw, epoch, batch, future_reward

    @staticmethod
    @ray.remote
    def _launch_individual_rewards(batch, config, tokenizer):
        reward_tensor, reward_extra_info = extract_reward(batch)
        return reward_tensor, reward_extra_info

    async def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """

        from verl.utils.tracking import Tracking

        self.logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        self._fit_update_weights()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            self.logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        self.progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        self.last_val_metrics = None
        self.max_steps_duration = 0

        self.prev_step_profile = False
        self.curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        self.next_step_profile = False

        # across epoch iterator
        continuous_iterator = self._create_continuous_iterator()
        # Start the first asynchronous generation task.
        batch_data_future = asyncio.create_task(self._async_gen_next_batch(continuous_iterator))
        while batch_data_future is not None:
            batch_data_future = await self.fit_step(batch_data_future, continuous_iterator)
            if self.is_last_step:
                return

    async def fit_step(self, batch_data_future, continuous_iterator):
        """
        Single-step training template method. Handles all logic for one training step.

        Flow:
        1. Pre-step processing -> 2. Get batch -> 3. Generate sequences ->
        4. Compute reward -> 5. Compute log_prob -> 6. Compute reward ->
        7. Compute advantage -> 8. Update critic -> 9. Update actor -> 10. Post-step processing

        Args:
            batch_data_future: batch future
        """
        self.metrics = {"training/global_step": self.global_steps, "training/epoch": self.epoch}
        self.timing_raw = {}
        # reward message
        self.future_reward = None
        self.reward_tensor = None
        self.reward_extra_infos_dict = {}

        self._fit_prepare_step()
        self._fit_start_profile()

        with marked_timer("step", self.timing_raw):
            batch, batch_data_future = await self._fit_generate(batch_data_future, continuous_iterator)

            # await asyncio.sleep(0) ensures:
            # Asynchronous tasks can start executing immediately
            # The event loop can handle other pending coroutines
            # Prevents computations in a certain phase from blocking the entire asynchronous workflow
            #
            # The purpose here is to ensure that after triggering
            # `self.async_rollout_manager.generate_sequences(gen_batch_output)`,
            # the subsequent relevant logic can proceed in a timely manner
            await asyncio.sleep(0)
            batch = self._fit_compute_reward(batch)
            await asyncio.sleep(0)
            batch = self._fit_compute_log_prob(batch)
            await asyncio.sleep(0)
            self._fix_injected_rollout_log_probs(batch)
            batch = self._fit_compute_ref_log_prob(batch)
            await asyncio.sleep(0)
            batch = self._fit_compute_critic(batch)
            await asyncio.sleep(0)
            batch = self._fit_compute_advantage(batch)
            await asyncio.sleep(0)
            batch = self._fit_update_critic(batch)
            await asyncio.sleep(0)
            batch = self._fit_update_actor(batch)
            await asyncio.sleep(0)
            self._fit_update_weights()
            await asyncio.sleep(0)
            self._fit_dump_data(batch)
            await asyncio.sleep(0)

        self._fit_validate()
        await asyncio.sleep(0)
        self._fit_save_checkpoint()
        await asyncio.sleep(0)
        self._fit_stop_profile()
        self._fit_collect_metrics(batch)
        self._fit_torch_memory()
        self._fit_experimental(batch)
        self._fit_postprocess_step()

        return batch_data_future

    async def _fit_generate(self, batch_data_future, continuous_iterator):
        metrics = self.metrics
        timing_raw = self.timing_raw

        with marked_timer("gen", timing_raw, color="red"):
            _metrics, _timing_raw, epoch, batch, future_reward = await batch_data_future
            batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            timing_raw.update(batch.meta_info["timing"])
            timing_raw.update(_timing_raw)
            metrics.update(_metrics)
            batch.meta_info.pop("timing", None)

        # sync weights from actor to rollout
        with marked_timer("sync_rollout_weights", timing_raw, color="purple"):
            self._fit_update_weights()
            await self.async_rollout_manager.clear_kv_cache()

        # async next generation
        if not self.is_last_step:
            batch_data_future = asyncio.create_task(self._async_gen_next_batch(continuous_iterator))
            await asyncio.sleep(0)
        else:
            batch_data_future = None

        return batch, batch_data_future

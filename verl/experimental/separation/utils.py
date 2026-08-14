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


import ray
from omegaconf import OmegaConf

from verl.trainer.ppo.ray_trainer import ResourcePoolManager
from verl.trainer.ppo.utils import Role, need_reference_policy


def _config_bool(config, key: str, default: bool = False) -> bool:
    value = OmegaConf.select(config, key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def create_resource_pool_manager(config, roles: list) -> ResourcePoolManager:
    """
    Create resource pool manager

    Args:
        config: Configuration object
        roles: List of roles that need to create resource pools

    Returns:
        ResourcePoolManager: Resource pool manager
    """
    resource_pool_spec = {}
    mapping = {}
    resource_pool_affinity = {}
    resource_pool_affinity_reserve_extra_gpus = {}
    ref_nnodes = OmegaConf.select(config, "ref.nnodes")
    ref_n_gpus_per_node = OmegaConf.select(config, "ref.n_gpus_per_node")
    affinity_enabled = _config_bool(config, "resource_pool_affinity.enabled", default=False)
    affinity_strict = _config_bool(config, "resource_pool_affinity.strict", default=False)
    affinity_resource_prefix = OmegaConf.select(config, "resource_pool_affinity.resource_prefix")
    if affinity_resource_prefix is None:
        affinity_resource_prefix = "physical_host_"
    use_separate_ref_pool = (
        Role.RefPolicy in roles
        and ref_nnodes is not None
        and ref_n_gpus_per_node is not None
        and int(ref_nnodes) > 0
        and int(ref_n_gpus_per_node) > 0
    )

    # Actor/Critic resource pool
    trainer_roles = [Role.Actor, Role.ActorRollout, Role.Critic, Role.RewardModel]
    if not use_separate_ref_pool:
        trainer_roles.append(Role.RefPolicy)
    if any(role in roles for role in trainer_roles):
        assert config.trainer.n_gpus_per_node > 0, "config.trainer.n_gpus_per_node must be greater than 0"
        assert config.trainer.nnodes > 0, "config.trainer.nnodes must be greater than 0"

        trainer_pool = [config.trainer.n_gpus_per_node] * config.trainer.nnodes
        resource_pool_spec["trainer_pool"] = trainer_pool
        if affinity_enabled and _config_bool(config, "resource_pool_affinity.trainer_pool", default=True):
            resource_pool_affinity["trainer_pool"] = str(affinity_resource_prefix)
            if _config_bool(config, "resource_pool_affinity.rollout_follow_trainer_pool", default=False):
                rollout_nnodes = OmegaConf.select(config, "rollout.nnodes", default=0)
                rollout_n_gpus_per_node = OmegaConf.select(config, "rollout.n_gpus_per_node", default=0)
                rollout_gpus = int(rollout_nnodes) * int(rollout_n_gpus_per_node)
                if rollout_gpus > 0:
                    resource_pool_affinity_reserve_extra_gpus["trainer_pool"] = rollout_gpus

        # Map training-related roles to the same resource pool
        for role in trainer_roles:
            if role in roles:
                mapping[role] = "trainer_pool"

    if use_separate_ref_pool:
        ref_pool = [int(ref_n_gpus_per_node)] * int(ref_nnodes)
        resource_pool_spec["ref_pool"] = ref_pool
        if affinity_enabled and _config_bool(config, "resource_pool_affinity.ref_pool", default=True):
            resource_pool_affinity["ref_pool"] = str(affinity_resource_prefix)
        mapping[Role.RefPolicy] = "ref_pool"

    # Rollout resource pool
    if Role.Rollout in roles:
        assert config.rollout.n_gpus_per_node > 0, "config.rollout.n_gpus_per_node must be greater than 0"
        assert config.rollout.nnodes > 0, "config.rollout.nnodes must be greater than 0"

    return ResourcePoolManager(
        resource_pool_spec=resource_pool_spec,
        mapping=mapping,
        resource_pool_affinity=resource_pool_affinity,
        resource_pool_affinity_strict=affinity_strict,
        resource_pool_affinity_reserve_extra_gpus=resource_pool_affinity_reserve_extra_gpus,
    )


def create_role_worker_mapping(config):
    """
    Create mapping from roles to worker classes

    Args:
        config: Configuration object

    Returns:
        dict: Mapping from roles to worker classes
    """
    # Select worker class based on strategy
    if config.trainer.get("use_legacy_worker_impl", "auto") != "disable":
        raise NotImplementedError(
            "Fully async policy or One step off policy does not support legacy worker implementation"
        )

    from verl.experimental.separation.engine_workers import DetachActorWorker
    from verl.single_controller.ray import RayWorkerGroup
    from verl.workers.engine_workers import TrainingWorker

    ray_worker_group_cls = RayWorkerGroup

    train_role = Role.Actor
    if config.get("async_training", {}).get("use_trainer_do_validate", False):
        train_role = Role.ActorRollout

    role_worker_mapping = {
        train_role: ray.remote(DetachActorWorker),
        Role.Critic: ray.remote(TrainingWorker),
    }

    # Add reference policy (if KL loss or reward is required)
    if need_reference_policy(config):
        role_worker_mapping[Role.RefPolicy] = ray.remote(DetachActorWorker)

    return role_worker_mapping, ray_worker_group_cls

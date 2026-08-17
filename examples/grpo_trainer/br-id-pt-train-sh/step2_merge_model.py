
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from pathlib import Path

# /home/work/oym_data1/bpo/cs_br_id_en/model/sft/gemmax2b/v4.1/v5.0rag
# lmt_beam_search_br_id_step_50_lora_merged_grpo_4.2_lora
# /home/work/oym_data1/bpo/cs_br_id_en/model/sft/lmt_1.7b/v4.1/v5.0rag

base_model = os.environ.get(
    "BASE_MODEL",
    "/home/work/oym_data1/bpo/cs_br_id_en/model/sft/lmt_1.7b/v4.1/v5.0rag",
)
adapter_dir = os.environ.get(
    "ADAPTER_DIR",
    "/home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/lmt_beamsearch/grpo_4.2_comet_lora/global_step_330/hf_lora/lora_adapter",
)
target_dir = os.environ.get(
    "TARGET_DIR",
    "/home/work/llm_model/haibo.ma/code/jupyter/bpo-br-id-en/trainmodel/grpo/lmt_br_id_step_330_lora_merged_grpo_4.2_lora",
)

base_path = Path(base_model)
adapter_path = Path(adapter_dir)
if not (base_path / "config.json").is_file():
    raise FileNotFoundError(f"Missing base model config.json under BASE_MODEL={base_model}")
if not (adapter_path / "adapter_config.json").is_file():
    raise FileNotFoundError(f"Missing LoRA adapter_config.json under adapter_dir={adapter_dir}")
if not (adapter_path / "adapter_model.safetensors").is_file():
    raise FileNotFoundError(f"Missing LoRA adapter_model.safetensors under adapter_dir={adapter_dir}")

tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

model = PeftModel.from_pretrained(model, adapter_dir)
model = model.merge_and_unload()

model.save_pretrained(target_dir, safe_serialization=True)
tokenizer.save_pretrained(target_dir)

print("merged model saved to:", target_dir)

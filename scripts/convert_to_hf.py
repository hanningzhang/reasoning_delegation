import argparse
import os
import sys
from argparse import Namespace

import torch
import torch.distributed.checkpoint as dist_cp
from transformers import AutoConfig

sys.path.append(os.path.join(os.environ.get("SLIME_DIR", "/root/slime"), "tools"))
import convert_torch_dist_to_hf as tool


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--origin-hf-dir", required=True)
    args = parser.parse_args()

    config = AutoConfig.from_pretrained(args.origin_hf_dir)
    megatron_args = Namespace(
        num_layers=config.num_hidden_layers,
        hidden_size=config.hidden_size,
        ffn_hidden_size=config.intermediate_size,
        num_attention_heads=config.num_attention_heads,
        num_query_groups=config.num_key_value_heads,
        kv_channels=config.head_dim,
        vocab_size=config.vocab_size,
        num_experts=None,
        q_lora_rank=None,
        untie_embeddings_and_output_weights=not config.tie_word_embeddings,
    )

    state_dict = {}
    dist_cp.state_dict_loader._load_state_dict(
        state_dict,
        storage_reader=tool.WrappedStorageReader(args.input_dir),
        planner=tool.EmptyStateDictLoadPlanner(),
        no_dist=True,
    )
    weights = {
        name: tensor.bfloat16()
        for name, tensor in state_dict.items()
        if torch.is_tensor(tensor) and name.split(".")[0] in ("embedding", "decoder", "output_layer")
    }
    tool.save_tensors(megatron_args, "qwen3", weights, args.output_dir, 5 * 1024**3, config.vocab_size)
    tool.copy_assets(args.origin_hf_dir, args.output_dir)


if __name__ == "__main__":
    main()

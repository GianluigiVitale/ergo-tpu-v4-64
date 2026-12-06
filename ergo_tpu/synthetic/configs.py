"""TINY / SMALL HF-style configs and TINY_RUNTIME overrides (group A, DESIGN §9.1). Pure data, no JAX."""
from __future__ import annotations

_BASE = {
    "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "bos_token_id": 2, "eos_token_id": 1,
    "pad_token_id": 0, "num_dense_blocks": 1, "global_attention_every_n_layers": 4, "global_attention_scale": None,
    "max_position_embeddings": 1048576, "moe_expert_output_rms_norm": True, "moe_latent_size": 0,
    "moe_load_balance_strategy": "deepseek", "moe_routed_scaling_factor": 2.8284271247461903,
    "moe_routing_method": "sigmoid_topk", "rms_norm_eps": 1e-12, "rope_theta": 1000000.0,
    "quantization_config": {"quant_method": "mxfp4"}, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
}

TINY = dict(_BASE, hidden_size=512, num_hidden_layers=8, num_attention_heads=64, num_key_value_heads=8,
            head_dim=32, local_attention_window=16, num_experts=32, num_experts_per_tok=4,
            moe_intermediate_size=512, intermediate_size=512, shared_intermediate_size=1024,
            first_dense_intermediate_size=2048, vocab_size=512, model_flavor="tiny")

SMALL = dict(_BASE, hidden_size=1024, num_hidden_layers=8, num_attention_heads=64, num_key_value_heads=8,
             head_dim=64, local_attention_window=64, num_experts=64, num_experts_per_tok=8,
             moe_intermediate_size=1024, intermediate_size=1024, shared_intermediate_size=2048,
             first_dense_intermediate_size=4096, vocab_size=4096, model_flavor="small")

TINY_RUNTIME = {
    "mesh_shape": (8, 4),
    "batch_lanes": 4,
    "decode_lane_buckets": (1, 4),
    "max_seq": 128,
    "prefill_chunks": (32, 64),
    "decode_steps_per_call": 8,
    "kernels": {
        "mxfp4_pack_tk": 512, "moe_tn": 128, "moe_prefill_pm": 32,
        "attn_decode_block_kv": 32, "attn_prefill_block_kv": 32, "attn_block_q": 32,
        "allow_untested_tiles": True, "interpret": True,
    },
}

# SPDX-License-Identifier: Apache-2.0
"""CPU launch checks for the image's v3 contract and the upstream v6 stack."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.model_executor.cuda_graph_config import default_cuda_graph_config
from sglang.srt.server_args import ServerArgs

from sglang_neuron.megakernel import upstream
from sglang_neuron.models.qwen35 import megakernel
from sglang_neuron.models.qwen35.config import KV_CP_ENV, KV_TM_ENV

if upstream.require().MEGAKERNEL_API_VERSION == 3:
    from sglang.srt.kernel_plugins.nvidia.binding import megakernel_config_disable_reasons
else:
    from sglang.srt.kernel_plugins.megakernel.validation import megakernel_config_disable_reasons


# Enough of the text configuration to exercise the real head, expert and page checks.
HF = SimpleNamespace(
    model_type=megakernel.MODEL_TYPE, num_hidden_layers=60, hidden_size=4096, head_dim=256,
    linear_num_key_heads=16, linear_num_value_heads=64, linear_key_head_dim=128, linear_value_head_dim=128,
    linear_conv_kernel_dim=4, num_attention_heads=32, num_key_value_heads=2, num_experts=512,
    num_experts_per_tok=10, moe_intermediate_size=1024, shared_expert_intermediate_size=1024, vocab_size=248320,
)


def reasons(**changes):
    options = dict(model_path="dummy", tp_size=128, ep_size=128, attn_dp_size=8, page_size=2048,
                   context_length=262144, chunked_prefill_size=16384, radix_cache_backend="neuron-chunk",
                   enable_torch_compile=True, cuda_graph_config=default_cuda_graph_config())
    args = ServerArgs(**(options | changes))
    return megakernel_config_disable_reasons(spec=megakernel.spec(), cfg=resolving_view(args), hf_config=HF)


class TestQwen35Launch(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {KV_CP_ENV: "1", KV_TM_ENV: "0"}))

    def test_aggregated_and_disaggregated_launches(self):
        self.assertEqual(reasons(), [])
        with patch.dict(os.environ, {KV_TM_ENV: "1"}):
            self.assertEqual(reasons(disaggregation_mode="prefill", enable_hierarchical_cache=True), [])
        with patch.dict(os.environ, {KV_CP_ENV: "16"}):
            self.assertEqual(reasons(disaggregation_mode="decode"), [])
            self.assertTrue(reasons(disaggregation_mode="prefill"))

    def test_kv_offload_is_left_to_platform_validation(self):
        for option in ("disaggregation_decode_enable_offload_kvcache", "enable_lmcache", "enable_flexkv"):
            with self.subTest(option=option):
                self.assertEqual(reasons(disaggregation_mode="decode", **{option: True}), [])

    def test_unsupported_options(self):
        unsupported = dict(
            pp_size=2, nnodes=2, enable_eplb=True, attn_cp_size=2, dcp_size=2, enable_prefill_cp=True,
            speculative_algorithm="EAGLE", enable_two_batch_overlap=True, enable_single_batch_overlap=True,
            enable_lora=True, lora_paths=["adapter"], enable_return_routed_experts=True,
            enable_return_indexer_topk=True, enable_hisparse=True, enable_memory_saver=True,
            enable_weights_cpu_backup=True, cpu_offload_gb=1, offload_group_size=1,
            enable_deterministic_inference=True, rl_on_policy_target="fsdp",
        )
        self.assertEqual(reasons(), [])
        for option, value in unsupported.items():
            with self.subTest(option=option):
                errors = reasons(**{option: value})
                self.assertTrue(errors)
                if megakernel.spec().api_version == 6:
                    self.assertIn(option, " ".join(errors).replace("-", "_"))

    def test_disabled_options_and_model_checks(self):
        self.assertEqual(reasons(lora_paths=[], cpu_offload_gb=0, offload_group_size=-1), [])
        self.assertTrue(reasons(enable_lora=False, lora_paths=["adapter"]))
        self.assertTrue(reasons(ep_size=1))
        self.assertTrue(reasons(kv_cache_dtype="fp8_e4m3"))
        self.assertTrue(reasons(mamba_ssm_dtype="bfloat16"))

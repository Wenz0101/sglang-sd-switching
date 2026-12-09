"""Helpers for iteration-level speculative decoding runtime toggles."""

from __future__ import annotations

import time

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.runner import DecodeCudaGraphRunner
from sglang.srt.runtime_context import get_exec
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import is_npu


def build_target_only_runtime_states(model_runner):
    """Build NONSD and hidden-state recovery backend/graph pairs.

    The target runner is configured as speculative for its lifetime. Capturing
    it as NONSD gives ordinary decode its own attention metadata and graph,
    while the recovery variant also returns hidden states for draft KV seeding.
    """
    tic = time.perf_counter()
    original_algorithm = model_runner.spec_algorithm
    original_return_hidden_states = (
        model_runner.server_args.enable_return_hidden_states
    )
    max_bs = 128
    if model_runner.server_args.disable_cuda_graph_padding:
        capture_bs = list(range(1, max_bs + 1))
    else:
        capture_bs = []
        bs = 1
        while bs <= max_bs:
            capture_bs.append(bs)
            bs *= 2
        if max_bs not in capture_bs:
            capture_bs.append(max_bs)

    model_runner.spec_algorithm = SpeculativeAlgorithm.NONE
    try:
        def build_state(return_hidden_states: bool):
            # ServerArgs is immutable after resolution; graph capture reads
            # hidden-state policy from the published feature config instead.
            with get_exec().features.override(
                enable_return_hidden_states=return_hidden_states
            ):
                backup_init = model_runner.init_new_workspace
                try:
                    attn_backend = model_runner._get_attention_backend(
                        init_new_workspace=False
                    )
                finally:
                    model_runner.init_new_workspace = backup_init

                graph_runner = None
                if not check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
                    if is_npu():
                        from sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner import (
                            NPUGraphRunner,
                        )

                        graph_runner_cls = NPUGraphRunner
                        graph_runner = graph_runner_cls(
                            model_runner, attn_backend=attn_backend
                        )
                    else:
                        graph_runner = DecodeCudaGraphRunner(
                            model_runner,
                            attn_backend=attn_backend,
                            capture_bs_override=capture_bs,
                        )
                return attn_backend, graph_runner

        target_state = build_state(original_return_hidden_states)
        recovery_state = (
            target_state
            if original_return_hidden_states
            else build_state(True)
        )
    finally:
        model_runner.spec_algorithm = original_algorithm

    return (*target_state, *recovery_state, time.perf_counter() - tic)

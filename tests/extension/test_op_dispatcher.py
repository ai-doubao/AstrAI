"""Contracts for per-operation dispatch and scoped selections."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from astrai.extension import (
    op_backend,
    op_context,
    snapshot_op_selection,
    swiglu,
    use_op_selection,
)
from astrai.extension.backend.attention import AttentionDispatcher


def test_selection_snapshot_moves_to_worker_and_restores():
    with op_backend(attention="torch_native", swiglu="torch"):
        snapshot = snapshot_op_selection()

    def worker():
        before = op_context.snapshot().get("attention")
        with use_op_selection(snapshot):
            inside = (
                op_context.snapshot().get("attention"),
                op_context.snapshot().get("swiglu"),
            )
        return before, inside, op_context.snapshot().get("attention")

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(worker).result() == (
            None,
            ("torch_native", "torch"),
            None,
        )


def test_swiglu_backward_uses_forward_graph_after_scope_exit():
    up = torch.randn(2, 8, requires_grad=True)
    gate = torch.randn(2, 8, requires_grad=True)
    reference_up = up.detach().clone().requires_grad_()
    reference_gate = gate.detach().clone().requires_grad_()

    with op_backend(swiglu="torch"):
        loss = swiglu(up, gate).sum()
    loss.backward()

    reference = (reference_up * torch.nn.functional.silu(reference_gate)).sum()
    reference.backward()
    torch.testing.assert_close(up.grad, reference_up.grad)
    torch.testing.assert_close(gate.grad, reference_gate.grad)


def test_attention_spec_checks_all_projected_inputs_for_backward():
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q)
    spec = AttentionDispatcher().build_spec(q, k, v, None, False)
    assert spec.needs_backward
    assert spec.phase == "train"


def test_context_choice_matches_snapshot_across_scopes_and_env(monkeypatch):
    from astrai.extension import set_op
    from astrai.extension.runtime import context

    monkeypatch.setattr(context, "_process_choices", None)
    monkeypatch.setenv("ASTR_OPS", "rotary=torch")
    assert op_context.choice("rotary") == ("torch", "env")
    assert op_context.choice("swiglu") == (None, "chain")

    with op_backend(swiglu="torch"):
        assert op_context.choice("swiglu") == ("torch", "context")
        assert op_context.choice("rotary") == ("torch", "env")
        snap = snapshot_op_selection()

    set_op("rotary", "cuda")
    assert op_context.choice("rotary") == ("cuda", "env")
    with use_op_selection(snap):
        assert op_context.choice("rotary") == ("torch", "env")
        assert op_context.choice("swiglu") == ("torch", "context")


@pytest.mark.cuda
def test_inference_mode_dispatch_preserves_strict_errors_and_numerics():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from astrai.extension import ExplicitSelectionError, apply_rotary_emb
    from astrai.extension.runtime.loader import is_available

    up = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(up)
    with torch.inference_mode():
        if is_available("swiglu"):
            with op_backend(swiglu="cuda"):
                out = swiglu(up, gate)
            torch.testing.assert_close(
                out.float(),
                (up.float() * torch.nn.functional.silu(gate.float())),
                atol=2e-2,
                rtol=2e-2,
            )
        with op_backend(swiglu="cuda"):
            with pytest.raises(ExplicitSelectionError):
                swiglu(up.T, gate.T)

        x = torch.randn(1, 4, 2, 16, device="cuda", dtype=torch.bfloat16)
        freqs = torch.randn(1, 4, 8, 2, device="cuda", dtype=torch.float32)
        if is_available("rotary_emb"):
            with op_backend(rotary="cuda"):
                rot = apply_rotary_emb(x, freqs)
            with op_backend(rotary="torch"):
                ref = apply_rotary_emb(x, freqs)
            torch.testing.assert_close(rot.float(), ref.float(), atol=2e-2, rtol=1e-2)
        with op_backend(rotary="cuda"):
            with pytest.raises(ExplicitSelectionError):
                apply_rotary_emb(x.cpu(), freqs.cpu())

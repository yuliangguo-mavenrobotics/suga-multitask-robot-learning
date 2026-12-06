from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.multiprocessing import spawn
from torch.nn.parallel import DistributedDataParallel

from suga.lora import RoutedLinear, Routing, attach_adapters, install_gates


class OneHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.action_out_proj = nn.Linear(1, 1, bias=False)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.action_out_proj(sample)


def test_task_banks_stay_private_and_only_shared_gradients_are_gated() -> None:
    model = nn.Module()
    model.action_out_proj = nn.Linear(3, 2)
    sample = torch.ones(1, 3)
    base = model.action_out_proj(sample).detach()
    routing = Routing()
    attach_adapters(model, tasks=2, rank=1, alpha=1, routing=routing)
    install_gates(model, routing)
    linear = model.action_out_proj
    assert isinstance(linear, RoutedLinear)
    with pytest.raises(RuntimeError, match="active task"):
        linear(sample)
    with routing.use(0):
        torch.testing.assert_close(linear(sample), base)
    with torch.no_grad():
        linear.task_lora_a.fill_(1)
        linear.task_lora_b[1].fill_(2)
    with routing.use(1):
        assert not torch.equal(linear(sample), base)
    with routing.use(0):
        torch.testing.assert_close(linear(sample), base)

    with routing.use(1):
        linear(sample).sum().backward()
    shared = linear.weight.grad.clone()
    private = linear.task_lora_b.grad.clone()
    assert private[0].count_nonzero() == 0
    assert private[1].count_nonzero() > 0
    model.zero_grad(set_to_none=True)
    with routing.use(1, gates=[1, 1, 1, 0.5]):
        linear(sample).sum().backward()
    torch.testing.assert_close(linear.weight.grad, shared * 0.5)
    torch.testing.assert_close(linear.task_lora_b.grad, private)


def ddp_worker(rank: int, store: str) -> None:
    """Run different task/gate pairs against one shared two-rank replica."""
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        model = OneHead()
        routing = Routing()
        attach_adapters(model, tasks=2, rank=1, alpha=1, routing=routing)
        install_gates(model, routing)
        linear = model.action_out_proj
        assert isinstance(linear, RoutedLinear)
        with torch.no_grad():
            linear.task_lora_a.fill_(1)
        ddp = DistributedDataParallel(model)
        with routing.use(rank, [1, 1, 1, 0.25 if rank == 0 else 1]):
            ddp(torch.tensor([[float(rank + 1)]])).sum().backward()

        # Rank 0's 1 is attenuated to 0.25 before averaging with rank 1's 2.
        torch.testing.assert_close(linear.weight.grad, torch.tensor([[1.125]]))
        # Each bank sees its task's full loss gradient, averaged over both ranks.
        torch.testing.assert_close(linear.task_lora_b.grad.flatten(), torch.tensor([0.5, 1.0]))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Torch has no CPU DDP backend")
def test_ddp_reduces_already_gated_shared_gradients(tmp_path: Path) -> None:
    spawn(ddp_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)

"""2-rank Gloo check of assert_ranks_synchronized tolerance/resync (used by tests/test_distributed.py)."""
import json
import os
from pathlib import Path
import sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, directory):
    os.environ.update(WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank))
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            init_method=(Path(directory) / "store").resolve().as_uri())
    from src.distributed import DistributedContext, assert_ranks_synchronized
    ctx = DistributedContext({"num devices": 2, "num_devices": 2, "device": "cpu"})
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3)
    with torch.no_grad():
        if rank == 1:
            model.weight[0, 0] += 1e-9 if abs(float(model.weight[0, 0])) < 1 else 0.0
            model.bias[1] += 1e-7
    small = assert_ranks_synchronized(model, ctx, "small", tolerance=1e-6)
    synced = assert_ranks_synchronized(model, ctx, "after", tolerance=0.0) is None
    with torch.no_grad():
        if rank == 1:
            model.bias[0] += 1e-3
    try:
        assert_ranks_synchronized(model, ctx, "large", tolerance=1e-6)
        raised = False
    except RuntimeError:
        raised = True
    if rank == 0:
        (Path(directory) / "resync.json").write_text(json.dumps(
            {"small": small, "small_synced": synced, "large_raised": raised}))
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(sys.argv[1],), nprocs=2, join=True)

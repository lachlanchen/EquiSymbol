"""A single owner per device, with bounded data-parallel collectives and resumable state."""
from contextlib import ExitStack, contextmanager
from datetime import timedelta
import fcntl
import os
from pathlib import Path
import time

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from research.vision_paths import gpu_lock


class Run:
    def __init__(self, devices, rank):
        self.gpus, self.rank = devices, rank
        self.world = len(devices)
        self.master = rank==0
        self.device = torch.device("cuda",rank)

    def distribute(self,module,**kwargs):
        if self.world==1:
            return module
        return DistributedDataParallel(module,device_ids=[self.rank],
            gradient_as_bucket_view=True, **kwargs)

    def objects(self, data):
        if self.world==1:
            return [data]
        result=[None]*self.world
        dist.all_gather_object(result,data)
        return result

    def barrier(self):
        if self.world>1:
            dist.barrier(device_ids=[self.rank])

    def sum(self,tensor):
        if self.world>1:
            dist.all_reduce(tensor)
        return tensor

    def usage(self):
        return self.objects(dict(physical=self.gpus[self.rank],name=torch.cuda.get_device_name(self.device),
            peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved()))


@contextmanager
def job(fraction=.61):
    rank=int(os.environ.get("LOCAL_RANK",0))
    ids=tuple(int(x) for x in os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    if ids not in ((0,),(1,),(0,1)) or int(os.environ.get("WORLD_SIZE","1"))!=len(ids):
        raise RuntimeError("Require one local worker for each selected GPU")
    with ExitStack() as stack:
        # Each worker must own its single physical card before any CUDA training operation.
        lock=stack.enter_context(gpu_lock().with_name(f"ilm_gpu{ids[rank]}.lock").open("a+"))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        torch.cuda.set_device(rank)
        torch.cuda.set_per_process_memory_fraction(fraction,rank)
        available,capacity=torch.cuda.mem_get_info()
        if available < capacity*fraction + 512*2**20:
            raise RuntimeError(f"GPU {ids[rank]} admission: {available} free")
        runner=Run(ids,rank)
        print("device",rank,torch.cuda.get_device_name(),available,capacity,flush=True)
        try:
            if len(ids)>1:
                dist.init_process_group("nccl",device_id=runner.device,timeout=timedelta(minutes=4))
            yield runner
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def atomic_state(path,state):
    path=Path(path)
    tmp=path.with_suffix(".part")
    torch.save(state,tmp)
    os.replace(tmp,path)

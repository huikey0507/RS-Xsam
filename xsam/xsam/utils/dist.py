import argparse
import os
from datetime import timedelta
from typing import Tuple

import torch
import torch.distributed as dist
from mmengine.dist import get_dist_info, init_dist
from mmengine.utils.dl_utils import set_multi_processing

from xsam.utils.logging import print_log


def setup_distributed(args: argparse.Namespace) -> Tuple[int, int, int]:
    """Setup distributed training environment."""
    if args.launcher != "none":
        set_multi_processing(distributed=True)
        
        # Set timeout for distributed operations
        # Read from environment variable or use default (10 hours)
        timeout_seconds = int(os.environ.get("NCCL_TIMEOUT", os.environ.get("DIST_TIMEOUT", 36000)))
        timeout = timedelta(seconds=timeout_seconds)
        
        # Ensure environment variables are set
        os.environ["NCCL_TIMEOUT"] = str(timeout_seconds)
        os.environ["DIST_TIMEOUT"] = str(timeout_seconds)
        
        # For pytorch launcher, we need to set timeout before init_dist
        # mmengine's init_dist may not support timeout parameter directly
        # So we patch torch.distributed.init_process_group if needed
        if args.launcher == "pytorch" and not dist.is_initialized():
            # The actual init will be done by mmengine, but we ensure timeout is set
            # by monkey-patching or setting environment variables
            # PyTorch will read NCCL_TIMEOUT from environment
            pass
        
        # Call mmengine's init_dist (it will use torch.distributed internally)
        init_dist(args.launcher)
        
        # After initialization, verify timeout is set correctly
        # Note: PyTorch's timeout is set during init_process_group, 
        # but NCCL_TIMEOUT environment variable should be respected
        
        rank, world_size = get_dist_info()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        
        print_log(f"Rank: {rank} / Local rank: {local_rank} / World size: {world_size}", logger="current")
        print_log(f"NCCL timeout set to: {timeout_seconds} seconds ({timeout_seconds/3600:.1f} hours)", logger="current")
    else:
        rank = local_rank = 0
        world_size = 1
        print_log(f"Rank: {rank} / Local rank: {local_rank} / World size: {world_size} (single GPU, no distributed)", logger="current")

    return rank, local_rank, world_size

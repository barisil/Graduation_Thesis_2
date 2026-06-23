import os
import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def make_dirs(*paths: str) -> None:
    for path in paths:
        os.makedirs(path, exist_ok=True)


def get_run_dirs(base_dir: str, algo: str, seed: int) -> dict:
    log_dir = os.path.join(base_dir, "logs", algo, f"seed_{seed}")
    model_dir = os.path.join(base_dir, "models", algo, f"seed_{seed}")
    make_dirs(log_dir, model_dir)
    return {"log_dir": log_dir, "model_dir": model_dir}

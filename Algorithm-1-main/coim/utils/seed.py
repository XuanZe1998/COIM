import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    # 固定主要随机源，保证实验尽量可复现。
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

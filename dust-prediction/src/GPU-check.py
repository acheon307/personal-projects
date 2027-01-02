import torch
print(torch.cuda.is_available())      # will be False on AMD
print(torch.backends.mps.is_available())   # for Apple, not AMD
print(torch.version.hip)              # ROCm version if built with ROCm

import os
import multiprocessing

print("Logical CPUs (threads):", os.cpu_count())
print("Physical cores:", multiprocessing.cpu_count())
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

x = torch.randn(2, 1, 64, 64)      # dummy grayscale batch (B, 1, H, W)
target = torch.ones(2, 16, 64, 64) # dummy target
T = 4

conv = nn.Conv2d(1, 16, kernel_size=3, padding=1)
spike_grad = surrogate.fast_sigmoid(slope=25)
lif = snn.Leaky(beta=0.9, spike_grad=spike_grad)

mem = lif.init_leaky()
spk_rec = []

for t in range(T):
    curr = conv(x)
    spk, mem = lif(curr, mem)
    spk_rec.append(spk)

out = torch.stack(spk_rec, dim=0).mean(dim=0) # (T, B, C, H, W) -> (B, C, H, W)
loss = nn.MSELoss()
loss = loss(out, target)
loss.backward()

print(torch.unique(spk), out.mean().item(), conv.weight.grad.abs().mean().item())


import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class SpikingResEnc(nn.Module):
    def __init__(self, in_ch, out_ch, beta=0.9, slope=25, norm="gn"):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn1 = nn.GroupNorm(8, out_ch) if norm == "gn" else nn.BatchNorm2d(out_ch)
        self.lif1 = snn.Leaky(beta, spike_grad=surrogate.fast_sigmoid(slope))

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn2 = nn.GroupNorm(8, out_ch) if norm == "gn" else nn.BatchNorm2d(out_ch)
        self.lif2 = snn.Leaky(beta, spike_grad=surrogate.fast_sigmoid(slope))

        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1),
            nn.GroupNorm(8, out_ch) if norm == "gn" else nn.BatchNorm2d(out_ch)
        )

    def init_mem(self):
        return (self.lif1.init_leaky(), self.lif2.init_leaky())
 
    def forward(self, x, mem1, mem2):
        spk1, mem1 = self.lif1(self.bn1(self.conv1(x)), mem1)
        spk2, mem2 = self.lif2(self.bn2(self.conv2(spk1)) + self.shortcut(x), mem2)

        return (spk2, mem1, mem2)


class SpikingDec(nn.Module):
    def __init__(self, up_ch, skip_ch, out_ch, beta=0.9, slope=25, norm="gn"):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(up_ch + skip_ch, out_ch, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(8, out_ch) if norm == "gn" else nn.BatchNorm2d(out_ch)
        self.lif = snn.Leaky(beta, spike_grad=surrogate.fast_sigmoid(slope))

    def init_mem(self):
        return self.lif.init_leaky()

    def forward(self, x, skip, mem):
        x = self.up(x)
        x = torch.concat([skip, x], dim=1)
        spk, mem = self.lif(self.norm(self.conv(x)), mem)

        return (spk, mem)
    
class SpikingResEncUNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=4, base=16, T=4, beta=0.9, slope=25, norm="gn"):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.T = T

        # encoder
        self.enc1 = SpikingResEnc(in_channels, base, beta, slope, norm)
        self.enc2 = SpikingResEnc(base, base * 2, beta, slope, norm)

        self.enc3a = SpikingResEnc(base * 2, base * 4, beta, slope, norm)
        self.enc3b = SpikingResEnc(base * 4, base * 4, beta, slope, norm)

        self.enc4a = SpikingResEnc(base * 4, base * 8, beta, slope, norm)
        self.enc4b = SpikingResEnc(base * 8, base * 8, beta, slope, norm)

        # bottleneck
        self.ba = SpikingResEnc(base * 8, base * 16, beta, slope, norm)
        self.bb = SpikingResEnc(base * 16, base * 16, beta, slope, norm)

        # decoder
        self.dec4 = SpikingDec(base * 16, base * 8, base * 8, beta, slope, norm)
        self.dec3 = SpikingDec(base * 8, base * 4, base * 4, beta, slope, norm)
        self.dec2 = SpikingDec(base * 4,base * 2, base * 2, beta, slope, norm)
        self.dec1 = SpikingDec(base * 2, base, base, beta, slope, norm)

        self.head = nn.Conv2d(base, num_classes, kernel_size=1)


    def forward(self, x):
        m_e1 = self.enc1.init_mem()
        m_e2 = self.enc2.init_mem()
        m_e3a, m_e3b = self.enc3a.init_mem(), self.enc3b.init_mem()
        m_e4a, m_e4b = self.enc4a.init_mem(), self.enc4b.init_mem()
        m_ba, m_bb = self.ba.init_mem(), self.bb.init_mem()

        m_d4 = self.dec4.init_mem()
        m_d3 = self.dec3.init_mem()
        m_d2 = self.dec2.init_mem()
        m_d1 = self.dec1.init_mem()

        logits_rec = []
        for t in range(self.T):
            e1, *m_e1 = self.enc1(x, *m_e1)
            e2, *m_e2 = self.enc2(self.pool(e1), *m_e2)

            e3a, *m_e3a = self.enc3a(self.pool(e2), *m_e3a)
            e3, *m_e3b = self.enc3b(e3a, *m_e3b)

            e4a, *m_e4a = self.enc4a(self.pool(e3), *m_e4a)
            e4, *m_e4b = self.enc4b(e4a, *m_e4b)

            ba, *m_ba = self.ba(self.pool(e4), *m_ba)
            b, *m_bb = self.bb(ba, *m_bb)

            d4, m_d4 = self.dec4(b, e4, m_d4)
            d3, m_d3 = self.dec3(d4, e3, m_d3)
            d2, m_d2 = self.dec2(d3, e2, m_d2)
            d1, m_d1 = self.dec1(d2, e1, m_d1)

            logits_rec.append(self.head(d1))

        return torch.stack(logits_rec, dim=0).mean(dim=0)



            

    

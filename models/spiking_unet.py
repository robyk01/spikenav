import torch 
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class SpikingDoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, beta=0.9, slope=25, norm='gn'):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1) 
        self.bn1 = nn.GroupNorm(8, out_ch) if norm == 'gn' else nn.BatchNorm2d(out_ch)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(slope=slope))

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1) 
        self.bn2 = nn.GroupNorm(8, out_ch) if norm == 'gn' else nn.BatchNorm2d(out_ch)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(slope=slope))

    def init_mem(self):
        return (self.lif1.init_leaky(), self.lif2.init_leaky())

    def forward(self, x, mem1, mem2):
        spk1, mem1 = self.lif1(self.bn1(self.conv1(x)), mem1)
        spk2, mem2 = self.lif2(self.bn2(self.conv2(spk1)), mem2)

        return (spk2, mem1, mem2)

class SpikingConvTranspose(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=2, stride=2, beta=0.9, slope=25, norm='gn'):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_channels=in_ch, out_channels=out_ch, kernel_size=kernel_size, stride=stride)
        self.norm = nn.GroupNorm(8, out_ch) if norm == 'gn' else nn.BatchNorm2d(out_ch)
        self.lif = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(slope=slope))

    def init_mem(self):
        return self.lif.init_leaky()

    def forward(self, x, mem):
        spk, mem = self.lif(self.norm(self.upconv(x)), mem)

        return (spk, mem)


class SpikingUNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=4, base=16, T=4, beta=0.9, slope=25, norm="gn", full_sop=False):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.T = T
        self.full_sop = full_sop

        # encoder
        self.enc1 = SpikingDoubleConv(in_channels, base, beta=beta, slope=slope, norm=norm) # MAC layer
        self.enc2 = SpikingDoubleConv(base, base*2, beta=beta, slope=slope, norm=norm) # SOP
        self.enc3 = SpikingDoubleConv(base*2, base*4, beta=beta, slope=slope, norm=norm) # SOP
        self.enc4 = SpikingDoubleConv(base*4, base*8, beta=beta, slope=slope, norm=norm) # SOP

        # bottleneck
        self.bottleneck = SpikingDoubleConv(base*8, base*16, beta=beta, slope=slope, norm=norm)

        # decoder
        self.up4 = nn.ConvTranspose2d(base*16, base*8, kernel_size=2, stride=2) if full_sop == False else SpikingConvTranspose(base*16, base*8, kernel_size=2, stride=2, beta=beta, slope=slope, norm=norm)
        self.dec4 = SpikingDoubleConv(base*16, base*8, beta=beta, slope=slope, norm=norm)

        self.up3 = nn.ConvTranspose2d(base*8, base*4, kernel_size=2, stride=2) if full_sop == False else SpikingConvTranspose(base*8, base*4, kernel_size=2, stride=2, beta=beta, slope=slope, norm=norm)
        self.dec3 = SpikingDoubleConv(base*8, base*4, beta=beta, slope=slope, norm=norm)

        self.up2 = nn.ConvTranspose2d(base*4, base*2, kernel_size=2, stride=2) if full_sop == False else SpikingConvTranspose(base*4, base*2, kernel_size=2, stride=2, beta=beta, slope=slope, norm=norm)
        self.dec2 = SpikingDoubleConv(base*4, base*2, beta=beta, slope=slope, norm=norm)

        self.up1 = nn.ConvTranspose2d(base*2, base, kernel_size=2, stride=2) if full_sop == False else SpikingConvTranspose(base*2, base, kernel_size=2, stride=2, beta=beta, slope=slope, norm=norm)
        self.dec1 = SpikingDoubleConv(base*2, base, beta=beta, slope=slope, norm=norm)

        # head
        self.head = nn.Conv2d(base, num_classes, kernel_size=1)

    def _up(self, layer, x, mem):
        return layer(x, mem) if self.full_sop == True else (layer(x), None)

    def forward(self, x):
        # membraine reset for each batch
        m_e1 = self.enc1.init_mem()
        m_e2 = self.enc2.init_mem()
        m_e3 = self.enc3.init_mem()
        m_e4 = self.enc4.init_mem()

        m_b = self.bottleneck.init_mem()

        m_d4 = self.dec4.init_mem()
        m_d3 = self.dec3.init_mem()
        m_d2 = self.dec2.init_mem()
        m_d1 = self.dec1.init_mem()

        m_u4 = self.up4.init_mem() if self.full_sop == True else None
        m_u3 = self.up3.init_mem() if self.full_sop == True else None
        m_u2 = self.up2.init_mem() if self.full_sop == True else None
        m_u1 = self.up1.init_mem() if self.full_sop == True else None

        logits_rec = []

        for t in range(self.T):
            # encoder
            e1, *m_e1 = self.enc1(x, *m_e1)
            e2, *m_e2 = self.enc2(self.pool(e1), *m_e2)
            e3, *m_e3 = self.enc3(self.pool(e2), *m_e3)
            e4, *m_e4 = self.enc4(self.pool(e3), *m_e4)

            # bottleneck
            b, *m_b = self.bottleneck(self.pool(e4), *m_b)

            # decoder
            u4, m_u4 = self._up(self.up4, b, m_u4)
            u4 = torch.cat([u4, e4], dim=1)
            d4, *m_d4 = self.dec4(u4, *m_d4)

            u3, m_u3 = self._up(self.up3, d4, m_u3)
            u3 = torch.cat([u3, e3], dim=1)
            d3, *m_d3 = self.dec3(u3, *m_d3)

            u2, m_u2 = self._up(self.up2, d3, m_u2)
            u2 = torch.cat([u2, e2], dim=1)
            d2, *m_d2 = self.dec2(u2, *m_d2)

            u1, m_u1 = self._up(self.up1, d2, m_u1)
            u1 = torch.cat([u1, e1], dim=1)
            d1, *m_d1 = self.dec1(u1, *m_d1)  

            logits_rec.append(self.head(d1))

        return torch.stack(logits_rec, dim=0).mean(dim=0)
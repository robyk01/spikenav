import torch 
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class SpikingDoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, beta=0.9, spike_grad=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1) # MAC layer
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1) # SOP layer
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def init_met(self):
        self.lif1.init_leaky()
        self.lif2.init_leaky()

    def forward(self, x, mem1, mem2):
        spk1, mem1 = self.lif1(self.bn1(self.conv1(x)), mem1)
        spk2, mem2 = self.lif2(self.bn2(self.conv2(spk1)), mem2)

        return (spk2, mem1, mem2)


class SpikingUNet(nn.Module):
    def __init__(self, in_ch=1, num_classes=4, base=16, T=4, beta=0.9, slope=25):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.T = T
        self.sg = surrogate.fast_sigmoid(slope=slope)

        # encoder
        self.enc1 = SpikingDoubleConv(1, base, beta=beta, spike_grad=self.sg)
        self.enc2 = SpikingDoubleConv(base, base*2, beta=beta, spike_grad=self.sg)
        self.enc3 = SpikingDoubleConv(base*2, base*4, beta=beta, spike_grad=self.sg)
        self.enc4 = SpikingDoubleConv(base*4, base*8, beta=beta, spike_grad=self.sg)

        # bottleneck
        self.bottleneck = SpikingDoubleConv(base*8, base*16, beta=beta, spike_grad=self.sg)

        # decoder
        self.up4 = nn.ConvTranspose2d(base*16, base*8, kernel_size=2, stride=2)
        self.dec4 = SpikingDoubleConv(base*16, base*8, beta=beta, spike_grad=self.sg)

        self.up3 = nn.ConvTranspose2d(base*8, base*4, kernel_size=2, stride=2)
        self.dec3 = SpikingDoubleConv(base*8, base*4, beta=beta, spike_grad=self.sg)

        self.up2 = nn.ConvTranspose2d(base*4, base*2, kernel_size=2, stride=2)
        self.dec2 = SpikingDoubleConv(base*4, base*2, beta=beta, spike_grad=self.sg)

        self.up1 = nn.ConvTranspose2d(base*2, base, kernel_size=2, stride=2)
        self.dec1 = SpikingDoubleConv(base*2, base, beta=beta, spike_grad=self.sg)

        # head
        self.head = nn.Conv2d(base, num_classes, kernel_size=1)
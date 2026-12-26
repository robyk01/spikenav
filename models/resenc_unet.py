import torch
import torch.nn as nn

class ResEnc(nn.Module):
    def __init__(self, in_ch, out_ch, norm="gn"):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn1 = nn.GroupNorm(8, out_ch) if norm == "gn" else nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn2 = nn.GroupNorm(8, out_ch) if norm == "gn" else nn.BatchNorm2d(out_ch)

        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1),
            nn.GroupNorm(8, out_ch) if norm == "gn" else nn.BatchNorm2d(out_ch)
        )

    def forward(self, x):
        h = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(h)) + self.shortcut(x))

        return out

class ResDec(nn.Module):
    def __init__(self, up_ch, skip_ch, out_ch, norm="gn"):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(skip_ch + up_ch, out_ch, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(8, out_ch) if norm == "gn" else nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()

    def forward(self, x, skip):
        h = self.up(x)
        h = torch.concat([h, skip], dim=1)
        out = self.relu(self.norm(self.conv(h)))

        return out

class ResEncUNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=4, base=16, norm="gn"):
        super().__init__()
        self.pool = nn.MaxPool2d(2)

        self.enc1 = ResEnc(in_channels, base, norm)
        self.enc2 = ResEnc(base, base * 2, norm)

        self.enc3a = ResEnc(base * 2, base * 4, norm)
        self.enc3b = ResEnc(base * 4, base * 4, norm)

        self.enc4a = ResEnc(base * 4, base * 8, norm)
        self.enc4b = ResEnc(base * 8, base * 8, norm)

        self.ba = ResEnc(base * 8, base * 16, norm)
        self.bb = ResEnc(base * 16, base * 16, norm)

        self.dec4 = ResDec(base * 16, base * 8, base * 8, norm)
        self.dec3 = ResDec(base * 8, base * 4, base * 4, norm)
        self.dec2 = ResDec(base * 4, base * 2, base * 2, norm)
        self.dec1 = ResDec(base * 2, base, base, norm)

        self.head = nn.Conv2d(base, num_classes, kernel_size=1)

    def forward(self, x):
        # encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))

        e3a = self.enc3a(self.pool(e2))
        e3b = self.enc3b(e3a)

        e4a = self.enc4a(self.pool(e3b))
        e4b = self.enc4b(e4a)

        # bottleneck
        ba = self.ba(self.pool(e4b))
        bb = self.bb(ba)

        # decoder
        d4 = self.dec4(bb, e4b)
        d3 = self.dec3(d4, e3b)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        return self.head(d1)



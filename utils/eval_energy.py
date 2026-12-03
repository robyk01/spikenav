import torch
import torch.nn as nn

def measure_model(model, x, is_snn=False):
    totals = {"macs": 0.0, "sops": 0.0}
    seen = set()

    def make_hook(name):
        def hook(mod, inp, out):
            x_in = inp[0]
            if isinstance(mod, nn.Conv2d):
                _, cout, hout, wout = out.shape
                kh, kw = mod.kernel_size
                layers_macs = cout * hout * wout * (mod.in_channels // mod.groups) * kh * kw

            elif isinstance(mod, nn.ConvTranspose2d):
                _, cin, hin, win = x_in.shape
                kh, kw = mod.kernel_size
                layer_macs = cin * hin * win * mod.out_channels * kh * kw

            elif isinstance(mod, nn.Linear):
                n_tokens = x_in.numel() // mod.in_features
                layer_macs = n_tokens * mod.in_features * mod.out_features

            if not is_snn:
                totals["macs"] += layer_macs
                if is_snn and name == "enc1.conv":
                    if name not in seen:
                        totals["macs"] += layer_macs
                else:
                    r_in = (x_in != 0).float().mean().item()
                    totals["sops"] += r_in * layer_macs

            return hook

    handles = [
        mod.register_forward_hook(make_hook(name))
        for name, mod in model.named_modules()
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear))
    ]

    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        for h in handles:
            h.remove()

    return totals
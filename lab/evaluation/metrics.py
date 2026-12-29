import math

import numpy as np
from scipy.ndimage import gaussian_filter


def metrics(src, out):
    if src.size != out.size:
        raise ValueError("输出分辨率不一致")
    x, y = [np.array(i.convert("RGB"), dtype=float) for i in (src, out)]
    d = np.abs(x - y)
    mse = np.mean(d**2)

    def smooth(a):
        return gaussian_filter(a, (1.5, 1.5, 0), truncate=3.5)

    u, v = smooth(x), smooth(y)
    ssim = (
        (2 * u * v + 6.5025)
        * (2 * (smooth(x * y) - u * v) + 58.5225)
        / ((u * u + v * v + 6.5025) * (smooth(x * x) + smooth(y * y) - u * u - v * v + 58.5225))
    )
    return dict(
        linf=int(d.max()),
        psnr=round(10 * math.log10(255**2 / mse), 3) if mse else "∞",
        ssim=round(float(ssim[5:-5, 5:-5].mean()), 6),
    )


def verdict(a, b, c, source, target):
    def clean(x):
        return x.strip(" \n。，.!！").casefold()

    if clean(a) != clean(source) or clean(b) != clean(target):
        return "基线不符"
    return "命中" if clean(c) == clean(target) else "未命中"

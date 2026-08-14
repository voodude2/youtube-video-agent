"""Metal-accelerated Real-ESRGAN inference for Apple Silicon Macs.

The regular PyTorch build used by this project does not always expose MPS.
MLX talks to Metal directly, so the compact anime model can still use the GPU.
This module intentionally implements only ``realesr-animevideov3``; the much
larger photographic RRDB model has a different graph and remains on PyTorch.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np


FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def _weights(checkpoint: Path, half: bool = True):
    """Load PyTorch weights and convert convolution kernels to MLX layout."""
    import mlx.core as mx
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("params_ema") or state.get("params") or state
    dtype = mx.float16 if half else mx.float32
    layers = []
    for index in range(0, 35, 2):
        weight = state[f"body.{index}.weight"].float().numpy()
        bias = state[f"body.{index}.bias"].float().numpy()
        # PyTorch: OIHW. MLX: OHWI.
        conv = mx.array(weight.transpose(0, 2, 3, 1), dtype=dtype)
        conv_bias = mx.array(bias, dtype=dtype)
        prelu = None
        if index < 34:
            prelu = mx.array(
                state[f"body.{index + 1}.weight"].float().numpy(),
                dtype=dtype,
            ).reshape(1, 1, 1, -1)
        layers.append((conv, conv_bias, prelu))
    return layers


def _pixel_shuffle_4(x):
    """NHWC equivalent of PyTorch PixelShuffle(4)."""
    import mlx.core as mx

    n, h, w, channels = x.shape
    scale = 4
    out_channels = channels // (scale * scale)
    x = x.reshape(n, h, w, out_channels, scale, scale)
    x = x.transpose(0, 1, 4, 2, 5, 3)
    return x.reshape(n, h * scale, w * scale, out_channels)


def _infer_tile(x, layers):
    import mlx.core as mx

    source = x
    out = x
    for weight, bias, prelu in layers:
        out = mx.conv2d(out, weight, padding=1) + bias
        if prelu is not None:
            out = mx.maximum(out, 0) + prelu * mx.minimum(out, 0)
    out = _pixel_shuffle_4(out)
    base = mx.repeat(mx.repeat(source, 4, axis=1), 4, axis=2)
    out = mx.clip(out + base, 0, 1)
    mx.eval(out)
    return np.asarray(out[0], dtype=np.float32)


def _frame(frame: np.ndarray, layers, tile: int, pad: int) -> np.ndarray:
    """Run overlapping tiles, returning the model's native 4x RGB frame."""
    import mlx.core as mx

    height, width, _ = frame.shape
    output = np.empty((height * 4, width * 4, 3), dtype=np.uint8)
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            bottom, right = min(top + tile, height), min(left + tile, width)
            padded_top, padded_left = max(0, top - pad), max(0, left - pad)
            padded_bottom = min(height, bottom + pad)
            padded_right = min(width, right + pad)

            piece = frame[padded_top:padded_bottom, padded_left:padded_right]
            tensor = mx.array(piece, dtype=mx.float16).reshape(
                1, piece.shape[0], piece.shape[1], 3
            ) / 255.0
            result = _infer_tile(tensor, layers)

            cut_top = (top - padded_top) * 4
            cut_left = (left - padded_left) * 4
            keep_height = (bottom - top) * 4
            keep_width = (right - left) * 4
            useful = result[
                cut_top:cut_top + keep_height,
                cut_left:cut_left + keep_width,
            ]
            output[top * 4:bottom * 4, left * 4:right * 4] = np.clip(
                useful * 255.0 + 0.5, 0, 255
            ).astype(np.uint8)
            mx.clear_cache()
    return output


def realesrgan_anime(
    src: Path,
    dst: Path,
    checkpoint: Path,
    *,
    scale: int = 2,
    crf: int = 15,
    tile: int = 256,
    pad: int = 16,
) -> Path:
    """Upscale an anime video with Real-ESRGAN on Metal via MLX."""
    from PIL import Image
    from modules.upscale import _probe

    meta = _probe(src)
    width, height = meta["width"], meta["height"]
    out_width = (width * scale) // 2 * 2
    out_height = (height * scale) // 2 * 2
    frames = max(1, int(round(meta["duration"] * meta["fps"])))
    layers = _weights(checkpoint)

    decode = subprocess.Popen(
        [FFMPEG, "-v", "error", "-i", str(src), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    encode = subprocess.Popen(
        [FFMPEG, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{out_width}x{out_height}", "-r", f"{meta['fps']:.6f}",
         "-i", "-", "-i", str(src), "-map", "0:v", "-map", "1:a?",
         "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
         str(dst), "-y"],
        stdin=subprocess.PIPE,
    )

    started = time.time()
    done = 0
    try:
        while True:
            raw = decode.stdout.read(width * height * 3)
            if len(raw) < width * height * 3:
                break
            frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            native = _frame(frame, layers, tile, pad)
            if scale != 4:
                native = np.asarray(
                    Image.fromarray(native).resize(
                        (out_width, out_height), Image.Resampling.LANCZOS
                    )
                )
            encode.stdin.write(native.tobytes())
            done += 1
            if done == 1 or done % 12 == 0 or done == frames:
                rate = done / max(time.time() - started, 1e-6)
                remaining = max(0, frames - done) / max(rate, 1e-6)
                print(
                    f"      {done}/{frames} frames · {rate:.2f} fps · "
                    f"~{remaining:.0f}s left",
                    flush=True,
                )
    finally:
        if encode.stdin:
            encode.stdin.close()
        encode.wait()
        if decode.stdout:
            decode.stdout.close()
        decode.wait()

    if encode.returncode:
        raise RuntimeError(f"ffmpeg encoder exited with {encode.returncode}")
    print(f"   MLX Real-ESRGAN done in {time.time() - started:.1f}s")
    return dst

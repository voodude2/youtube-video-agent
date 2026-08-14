"""
Upscale
-------
Take a finished video and make a larger one.

Two backends, and the difference between them is worth being blunt about.

`lanczos` is classical resampling. It has no idea what it is looking at: it
interpolates between the pixels that exist and cannot add detail that was not
there, because there is nowhere for that detail to come from. Paired with a
restrained unsharp pass it makes a clean, honest 4K file out of a 1080p one.
It needs nothing installed, runs in seconds, and never invents anything.

`realesrgan` is a small convolutional network that has been shown millions of
degraded/clean image pairs and has learned what plausible detail looks like.
On flat vector and cartoon artwork — which is what this channel makes — it is
dramatically better than resampling, because the thing it is best at is
reconstructing hard edges and flat colour fields. It also, unavoidably,
invents: what comes out is a confident guess about detail the source never
recorded. For animation that is exactly what you want. For anything
documentary it is worth knowing you are no longer looking at a photograph.

Neither one is a substitute for rendering large in the first place. If the
source is this pipeline's own output, `--high` uses real pixels from the
generated stills and will beat any upscale of a 1080p export.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Where a downloaded network lives. Kept out of the project tree so a checkout
# stays small and so a re-clone does not silently lose it.
MODEL_DIR = Path.home() / ".cache" / "youtube-agent" / "upscale"

MODELS = {
    # Compact network trained for anime and cartoon video specifically. Tiny,
    # fast, and the right choice for flat vector art.
    "animevideo": {
        "file": "realesr-animevideov3.pth",
        "url": ("https://github.com/xinntao/Real-ESRGAN/releases/download/"
                "v0.2.5.0/realesr-animevideov3.pth"),
        "approx_mb": 2.4,
        "arch": "compact",
        "scale": 4,
    },
    # General-purpose photographic model. Larger and slower; use for footage.
    "general": {
        "file": "RealESRGAN_x4plus.pth",
        "url": ("https://github.com/xinntao/Real-ESRGAN/releases/download/"
                "v0.1.0/RealESRGAN_x4plus.pth"),
        "approx_mb": 64.0,
        "arch": "rrdb",
        "scale": 4,
    },
}


def _torch_device(torch_module=None):
    """Choose the fastest PyTorch device available on this computer."""
    if torch_module is None:
        import torch as torch_module

    # CUDA must be checked explicitly. The old MPS-or-CPU expression made an
    # RTX workstation render on its CPU even when a CUDA-enabled wheel was
    # installed and visible to PyTorch.
    if torch_module.cuda.is_available():
        return torch_module.device("cuda")
    mps = getattr(torch_module.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch_module.device("mps")
    return torch_module.device("cpu")


def _probe(path: Path) -> dict:
    """Width, height, fps and duration, read straight off the container."""
    import json as _json

    probe = shutil.which("ffprobe") or FFMPEG.replace("ffmpeg", "ffprobe")
    if Path(probe).exists():
        out = subprocess.run(
            [probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,r_frame_rate,duration", "-of", "json", str(path)],
            capture_output=True, text=True).stdout
        stream = (_json.loads(out).get("streams") or [{}])[0]
        num, _, den = (stream.get("r_frame_rate") or "0/1").partition("/")
        return {
            "width": int(stream.get("width") or 0),
            "height": int(stream.get("height") or 0),
            "fps": float(num) / float(den or 1),
            "duration": float(stream.get("duration") or 0),
        }

    # No ffprobe beside ffmpeg: parse what ffmpeg says on stderr instead.
    import re

    info = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True).stderr
    size = re.search(r"(\d{2,5})x(\d{2,5})", info)
    fps = re.search(r"([\d.]+) fps", info)
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    return {
        "width": int(size.group(1)) if size else 0,
        "height": int(size.group(2)) if size else 0,
        "fps": float(fps.group(1)) if fps else 0.0,
        "duration": (int(dur.group(1)) * 3600 + int(dur.group(2)) * 60
                     + float(dur.group(3))) if dur else 0.0,
    }


def lanczos(src: Path, dst: Path, scale: int = 2, sharpen: float = 0.6,
            crf: int = 16) -> Path:
    """
    Classical resample plus a restrained sharpen. No model, no download.

    The unsharp pass is deliberately mild. Resampling softens edges and a
    little sharpening puts the apparent crispness back; more than a little
    produces halos, which read as "cheaply upscaled" far more loudly than
    softness ever did.
    """
    meta = _probe(src)
    out_w = (meta["width"] * scale) // 2 * 2
    out_h = (meta["height"] * scale) // 2 * 2

    started = time.time()
    subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(src),
         "-vf", f"scale={out_w}:{out_h}:flags=lanczos,"
                f"unsharp=5:5:{sharpen}:5:5:0.0",
         "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
         str(dst), "-y"],
        check=True)

    print(f"   {meta['width']}x{meta['height']} → {out_w}x{out_h}  "
          f"lanczos+unsharp  {time.time() - started:.1f}s")
    return dst


def interpolate(src: Path, dst: Path, fps: int = 60, crf: int = 16) -> Path:
    """
    Invent the frames between the frames, so motion reads as smooth.

    This is not the same thing as a higher frame rate in the container: it
    estimates motion between each pair of real frames and paints new ones along
    those vectors. On filmed movement that works well, because the camera
    recorded a continuous world and the vectors are real.

    On animation it is the hardest case there is. Hand-drawn work is animated
    "on twos" — twelve unique drawings a second held for two frames each — so
    the estimator keeps finding motion between identical images and inventing
    it where there was none. Expect smearing on fast cuts, and keep the
    un-interpolated file.
    """
    started = time.time()
    subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(src),
         "-vf", f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:"
                f"me_mode=bidir:vsbmc=1",
         "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
         str(dst), "-y"], check=True)
    print(f"   → {fps}fps  {time.time() - started:.0f}s")
    return dst


def _build_compact(num_feat: int = 64, num_conv: int = 16, scale: int = 4):
    """
    SRVGGNetCompact — the network `realesr-animevideov3` was trained as.

    Written out here rather than pulled in with `basicsr`, which would drag in
    torchvision and a chain of pinned dependencies to describe thirty-five
    layers. The shape was read off the checkpoint, not guessed: 64 feature
    maps, sixteen conv/PReLU blocks, and a final conv emitting 3 x 4 x 4 = 48
    channels for the pixel shuffle.

    The nearest-neighbour residual at the end matters. The network only has to
    learn the *difference* between a crude enlargement and a good one, which is
    why something this small can do the job at all.
    """
    from torch import nn

    layers = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
    for _ in range(num_conv):
        layers += [nn.Conv2d(num_feat, num_feat, 3, 1, 1),
                   nn.PReLU(num_parameters=num_feat)]
    layers.append(nn.Conv2d(num_feat, 3 * scale * scale, 3, 1, 1))

    class Compact(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.ModuleList(layers)
            self.upsampler = nn.PixelShuffle(scale)
            self.scale = scale

        def forward(self, x):
            out = x
            for layer in self.body:
                out = layer(out)
            out = self.upsampler(out)
            base = nn.functional.interpolate(x, scale_factor=self.scale,
                                             mode="nearest")
            return out + base

    return Compact()


def _build_rrdb(num_feat: int = 64, num_block: int = 23, grow: int = 32,
                scale: int = 4):
    """
    RRDBNet — the architecture `RealESRGAN_x4plus` was trained as.

    Much larger than the compact anime network: 23 residual-in-residual dense
    blocks against sixteen plain convolutions, which is why it is 64 MB rather
    than 2.4 and why it is slower per frame. The extra capacity is spent on
    photographic texture — skin, hair, fabric, grain — that the anime model
    was never asked to reproduce.

    Shapes read off the checkpoint: 64 features, 23 blocks, growth 32, and two
    nearest-neighbour upsampling stages for 4x.
    """
    import torch
    from torch import nn

    class Dense(nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(1, 6):
                setattr(self, f"conv{i}",
                        nn.Conv2d(num_feat + (i - 1) * grow,
                                  grow if i < 5 else num_feat, 3, 1, 1))
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self):
            super().__init__()
            self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

        def forward(self, x):
            return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_first = nn.Conv2d(3, num_feat, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB() for _ in range(num_block)])
            self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)
            self.scale = scale

        def forward(self, x):
            feat = self.conv_first(x)
            feat = feat + self.conv_body(self.body(feat))
            for conv in (self.conv_up1, self.conv_up2):
                feat = self.lrelu(conv(nn.functional.interpolate(
                    feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    return Net()


def _load(name: str, device, half: bool = False):
    """
    Load a checkpoint into its architecture.

    `half` runs the network in float16. On this kind of model it is close to
    free: the weights are small, the arithmetic is a long chain of 3x3
    convolutions, and the output is quantised to 8-bit pixels at the end
    anyway, so the extra precision was being thrown away regardless.
    """
    import torch

    spec = MODELS[name]
    state = torch.load(model_path(name), map_location="cpu", weights_only=True)
    state = state.get("params_ema") or state.get("params") or state
    net = (_build_compact(scale=spec["scale"]) if spec["arch"] == "compact"
           else _build_rrdb(scale=spec["scale"]))
    net.load_state_dict(state, strict=True)
    net = net.eval().to(device)
    if half and device.type != "cpu":
        net = net.half()
    return net


def _upscale_tiled(net, x, native: int, tile: int, pad: int):
    """
    Run the network over one frame in overlapping tiles.

    The photographic network holds activations for 23 blocks at 64 channels
    and then grows the frame fourfold. On a 1920x1080 input that is tens of
    gigabytes of intermediate tensor, and on unified memory it does not fail
    cleanly — it falls into swap and sits there at zero per cent CPU looking
    like a hang. That is exactly what happened the first time.

    Tiling bounds the peak. Each tile is taken with `pad` pixels of context on
    every side and that margin is cut off after upscaling, so the network
    always sees a neighbourhood around what it is reconstructing and the seams
    do not show.
    """
    import torch

    _, _, h, w = x.shape
    out = torch.zeros((1, 3, h * native, w * native), dtype=x.dtype, device=x.device)

    for top in range(0, h, tile):
        for left in range(0, w, tile):
            bottom, right = min(top + tile, h), min(left + tile, w)
            # Padded region actually fed to the network.
            pt, pl = max(0, top - pad), max(0, left - pad)
            pb, pr = min(h, bottom + pad), min(w, right + pad)

            with torch.inference_mode():
                piece = net(x[:, :, pt:pb, pl:pr])

            # Where the useful part of that output starts, in output pixels.
            cut_top, cut_left = (top - pt) * native, (left - pl) * native
            keep_h, keep_w = (bottom - top) * native, (right - left) * native
            out[:, :, top * native:bottom * native, left * native:right * native] = \
                piece[:, :, cut_top:cut_top + keep_h, cut_left:cut_left + keep_w]

    return out


def realesrgan(src: Path, dst: Path, name: str = "animevideo",
               scale: int = 2, crf: int = 16, half: bool = True,
               tile: int = 0, pad: int = 24) -> Path:
    """
    Upscale every frame through the network, then re-encode with the original audio.

    Frames are streamed rather than extracted to disk: a ten-second 1080p clip
    is 254 frames, and at 4x that is several gigabytes of PNG nobody wants
    written twice. ffmpeg decodes into a pipe, each frame goes through the net,
    and the result goes straight back out to a second ffmpeg.

    `scale` is the FINAL multiplier and may be smaller than the model's native
    4x — asking for 2x runs the network at 4x and resamples back down, which
    is still far better than resampling up from the source.
    """
    if not have_model(name):
        raise FileNotFoundError(
            f"model not downloaded — {describe_download(name)}")

    # The project's PyTorch wheel does not expose MPS on every macOS setup.
    # MLX talks to Metal directly and is substantially faster for the compact
    # anime model, so prefer it on Apple Silicon and retain PyTorch as the
    # portable fallback. The RRDB photographic model has a different graph.
    if name == "animevideo":
        try:
            import mlx.core  # noqa: F401
            from modules.upscale_mlx import realesrgan_anime

            print("   using MLX/Metal backend", flush=True)
            return realesrgan_anime(
                src, dst, model_path(name), scale=scale, crf=crf,
                tile=tile or 768, pad=min(pad, 24),
            )
        except (ImportError, RuntimeError) as exc:
            print(f"   MLX unavailable ({exc}); falling back to PyTorch",
                  flush=True)

    import numpy as np
    import torch

    device = _torch_device(torch)
    half = half and device.type != "cpu"
    net = _load(name, device, half=half)
    dtype = torch.float16 if half else torch.float32
    native = MODELS[name]["scale"]

    meta = _probe(src)
    w, h = meta["width"], meta["height"]
    out_w, out_h = (w * scale) // 2 * 2, (h * scale) // 2 * 2
    frames = max(1, int(round(meta["duration"] * meta["fps"])))

    # The big photographic network cannot take a whole 1080p frame at once.
    if tile == 0 and MODELS[name]["arch"] == "rrdb" and w * h > 640 * 640:
        tile = 384 if device.type == "cuda" else 256
    elif tile == 0 and device.type == "cuda" and w * h > 1280 * 720:
        # The compact anime model is small, but a full 4x output plus feature
        # maps can still waste several GB at 1080p. Tiling keeps CUDA memory
        # bounded and makes 8-24 GB NVIDIA cards reliable.
        tile = 768
    print(f"   {w}x{h} → {out_w}x{out_h}  {name} on {device.type}"
          f"{' fp16' if half else ''}"
          f"{f' tile={tile}' if tile else ''}  ~{frames} frames")

    decode = subprocess.Popen(
        [FFMPEG, "-v", "error", "-i", str(src), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    encode = subprocess.Popen(
        [FFMPEG, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{out_w}x{out_h}", "-r", f"{meta['fps']:.6f}", "-i", "-",
         "-i", str(src), "-map", "0:v", "-map", "1:a?",
         "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
         str(dst), "-y"], stdin=subprocess.PIPE)

    started, done = time.time(), 0
    try:
        while True:
            raw = decode.stdout.read(w * h * 3)
            if len(raw) < w * h * 3:
                break
            arr = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            x = torch.from_numpy(arr.copy()).to(device)
            x = x.permute(2, 0, 1).unsqueeze(0).to(dtype).div_(255.0)

            if tile:
                y = _upscale_tiled(net, x, native, tile, pad).clamp_(0, 1)
            else:
                with torch.inference_mode():
                    y = net(x).clamp_(0, 1)
            if (out_w, out_h) != (w * native, h * native):
                y = torch.nn.functional.interpolate(
                    y.float(), size=(out_h, out_w), mode="bicubic",
                    align_corners=False).clamp_(0, 1)

            out = (y.float().squeeze(0).permute(1, 2, 0) * 255).round().to(torch.uint8)
            encode.stdin.write(out.cpu().numpy().tobytes())

            done += 1
            if done % 25 == 0 or done == frames:
                rate = done / max(time.time() - started, 1e-6)
                left = max(0, frames - done) / max(rate, 1e-6)
                print(f"      {done}/{frames} frames · {rate:.1f} fps · "
                      f"~{left:.0f}s left", flush=True)
    finally:
        if encode.stdin:
            encode.stdin.close()
        encode.wait()
        decode.stdout.close()
        decode.wait()

    print(f"   done in {time.time() - started:.0f}s")
    return dst


def model_path(name: str) -> Path:
    return MODEL_DIR / MODELS[name]["file"]


def have_model(name: str) -> bool:
    path = model_path(name)
    return path.exists() and path.stat().st_size > 100_000


def describe_download(name: str) -> str:
    spec = MODELS[name]
    return (f"{spec['file']} — {spec['approx_mb']} MB from {spec['url']}, "
            f"saved to {model_path(name)}")

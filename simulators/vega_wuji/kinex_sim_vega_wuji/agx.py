"""AgX display transform for ovrtx HdrColor (scene-linear Rec.709) with checks.

Copied unchanged from kinex_sim_g1_newton/agx.py (itself from the HALO cinema
tool) so the vega_wuji backend does not depend on another simulator package. `render.py`
calls it for spectator and hero stills; the onboard sensor streams use the
numpy approximation in `render.agx_display` instead (checked against this
exact transform by `render.py agx-check`).

Run with Blender's bundled Python, which has PyOpenColorIO, OpenImageIO and
numpy:

  /home/fwu91/.local/opt/blender-4.2.3-linux-x64/4.2/python/bin/python3.11 agx.py \
      <in.npz> <out.png> [--look "AgX - Base Contrast"] [--ev 0] [--depth out_depth.png]

The input holds `hdr` (H, W, 4) in scene-linear Rec.709 with the camera's
physical exposure already applied (ovrtx OmniRtxCameraExposureAPI_1). The
output is 8-bit sRGB through Blender's AgX view, with triangular (TPDF)
dither of one code value before quantisation. Printed metrics:

  clipped_frac      pixels with a display channel at 255 (blown highlights)
  scene_over_white  pixels whose scene luminance exceeds the AgX white point
                    (+12.47 EV over 0.18); AgX rolls these off, they do not clip
  plateau_px        mean run of identical 8-bit codes along rows inside smooth
                    gradients, without and with dither (long runs = banding)
  max_step          largest code step between neighbours in smooth gradients

Batch mode for the film (render_film.py stages HDR frames as npz files):

  agx.py watch <staging_dir> <log.jsonl>
      Converts every staged `<name>.npz` (keys hdr, dst) to its 8-bit AgX
      PNG at `dst`, reads the PNG back, and deletes the npz only when the
      read-back pixels equal the written ones. Exits when `<staging_dir>/DONE`
      exists and no npz is left.
"""
import argparse
import json

import numpy as np
import OpenImageIO as oiio
import PyOpenColorIO as OCIO

CONFIG = "/home/fwu91/.local/opt/blender-4.2.3-linux-x64/4.2/datafiles/colormanagement/config.ocio"
LUMA = np.array([.2126, .7152, .0722], np.float32)
AGX_WHITE = .18 * 2 ** 12.47


_PROCESSORS = {}


def processor(look):
    if look not in _PROCESSORS:
        _PROCESSORS[look] = _processor(look)
    return _PROCESSORS[look]


def _processor(look):
    config = OCIO.Config.CreateFromFile(CONFIG)
    transform = OCIO.DisplayViewTransform(src="Linear Rec.709", display="sRGB", view="AgX")
    if look and look != "None":
        group = OCIO.GroupTransform()
        group.appendTransform(OCIO.LookTransform(src="Linear Rec.709", dst="Linear Rec.709", looks=look))
        group.appendTransform(transform)
        transform = group
    return config.getProcessor(transform).getDefaultCPUProcessor()


def display(hdr, look="None", ev=0.0):
    rgb = np.ascontiguousarray(np.nan_to_num(hdr[..., :3].astype(np.float32), nan=0., posinf=0.) * 2.0 ** ev)
    rgb = np.clip(rgb, 0, None)
    processor(look).applyRGB(rgb)
    return np.clip(rgb, 0, 1)


def quantise(img, dither, seed=7):
    x = img * 255.0
    if dither:
        rng = np.random.default_rng(seed)
        x = x + rng.random(x.shape, np.float32) - rng.random(x.shape, np.float32)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def banding(img, undithered, dithered):
    """Smooth gradients: pixels whose float luminance changes by less than one
    8-bit code per pixel in x and y (but is not flat), with every neighbour in
    a 5 x 5 window also smooth. Inside them, report the mean run of identical
    codes along rows and the largest code step between horizontal neighbours.
    Long runs or steps above 2 codes are visible banding."""
    lum = img @ LUMA * 255
    gx = np.abs(np.gradient(lum, axis=1))
    gy = np.abs(np.gradient(lum, axis=0))
    smooth = (gx < 1) & (gy < 1) & (np.maximum(gx, gy) > .02)
    core = smooth.copy()
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            core &= np.roll(np.roll(smooth, dy, 0), dx, 1)
    pair = core[:, :-1] & core[:, 1:]
    stats = {"smooth_fraction": round(float(core.mean()), 4)}
    for name, q in (("undithered", undithered), ("dithered", dithered)):
        l8 = q.astype(np.float32) @ LUMA
        same = np.abs(np.diff(l8, axis=1)) < .5
        runs = []
        for row in range(0, l8.shape[0], 4):
            seq = np.where(pair[row], same[row], False).astype(np.int8)
            edges = np.flatnonzero(np.diff(np.concatenate([[0], seq, [0]])))
            runs.extend((edges[1::2] - edges[::2] + 1).tolist())
        steps = np.abs(np.diff(q.astype(np.int16), axis=1)).max(-1)[pair]
        stats[name] = dict(plateau_px=round(float(np.mean(runs)), 2) if runs else None,
                           p99_plateau_px=int(np.percentile(runs, 99)) if runs else None,
                           max_step=int(steps.max()) if steps.size else None)
    return stats


def write_png(path, rgb8):
    out = oiio.ImageOutput.create(path)
    out.open(path, oiio.ImageSpec(rgb8.shape[1], rgb8.shape[0], 3, oiio.UINT8))
    out.write_image(np.ascontiguousarray(rgb8))
    out.close()


def depth_png(depth, path):
    """Normalised depth: near = white, far = black, background (inf) black;
    range from the 1st to 99th percentile of the finite depths, on 16 bits."""
    finite = np.isfinite(depth) & (depth > 0)
    lo, hi = np.percentile(depth[finite], [1, 99])
    v = np.zeros(depth.shape, np.float32)
    v[finite] = 1 - np.clip((depth[finite] - lo) / (hi - lo), 0, 1)
    out = oiio.ImageOutput.create(path)
    out.open(path, oiio.ImageSpec(depth.shape[1], depth.shape[0], 1, oiio.UINT16))
    out.write_image(np.ascontiguousarray(np.rint(v * 65535).astype(np.uint16).reshape(*depth.shape, 1)))
    out.close()
    return dict(near_m=round(float(lo), 3), far_m=round(float(hi), 3), background_frac=round(float(1 - finite.mean()), 4))


def watch(staging, log_path):
    """Convert staged HDR frames until the renderer signals DONE."""
    import os
    import time
    from pathlib import Path
    staging = Path(staging)
    converted = 0
    with open(log_path, "a") as log:
        while True:
            done = (staging / "DONE").exists()  # read before listing: no frame can be missed
            todo = sorted(staging.glob("*.npz"))
            for src in todo:
                data = np.load(src)
                hdr, dst = data["hdr"].astype(np.float32), str(data["dst"])
                rgb8 = quantise(display(hdr), True)
                tmp = dst + ".tmp.png"
                write_png(tmp, rgb8)
                back = oiio.ImageInput.open(tmp)
                pixels = back.read_image(format=oiio.UINT8)
                back.close()
                if pixels is None or pixels.shape != rgb8.shape or not np.array_equal(pixels, rgb8):
                    raise SystemExit(f"read-back mismatch for {dst}")
                os.replace(tmp, dst)
                lum = np.nan_to_num(hdr[..., :3]) @ LUMA
                log.write(json.dumps(dict(png=dst, nonfinite=int((~np.isfinite(hdr[..., :3])).sum()),
                                          clipped_frac=round(float((rgb8.max(-1) >= 255).mean()), 6),
                                          scene_over_white=round(float((lum > AGX_WHITE).mean()), 6),
                                          lum_p50=round(float(np.median(lum)), 5))) + "\n")
                log.flush()
                src.unlink()  # verified: drop the HDR staging file
                converted += 1
            if done and not todo:
                break
            if not todo:
                time.sleep(.2)
    print(json.dumps(dict(converted=converted)))


def main():
    import sys
    if sys.argv[1] == "watch":
        return watch(*sys.argv[2:4])
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--look", default="None")
    ap.add_argument("--ev", type=float, default=0.0)
    ap.add_argument("--depth")
    a = ap.parse_args()
    data = np.load(a.src)
    hdr = data["hdr"].astype(np.float32)
    img = display(hdr, a.look, a.ev)
    plain, dithered = quantise(img, False), quantise(img, True)
    write_png(a.dst, dithered)
    lum = np.nan_to_num(hdr[..., :3]) @ LUMA * 2.0 ** a.ev
    report = dict(out=a.dst, look=a.look, ev=a.ev, shape=list(hdr.shape[:2]),
                  scene_lum_p50=float(np.median(lum)), scene_lum_p99=float(np.percentile(lum, 99)),
                  scene_lum_p999=float(np.percentile(lum, 99.9)), scene_lum_max=float(lum.max()),
                  nonfinite=int((~np.isfinite(hdr[..., :3])).sum()),
                  clipped_frac=float((dithered.max(-1) >= 255).mean()),
                  clipped_frac_undithered=float((plain.max(-1) >= 255).mean()),
                  scene_over_white=float((lum > AGX_WHITE).mean()), banding=banding(img, plain, dithered))
    if a.depth:
        report["depth"] = depth_png(data["depth"], a.depth)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

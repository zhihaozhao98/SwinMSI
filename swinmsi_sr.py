# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "torch>=2.5,<3",
#     "numpy>=1.26,<3",
#     "scipy>=1.11,<2",
#     "scikit-image>=0.22,<1",
#     "matplotlib>=3.8,<4",
#     "pyimzml>=1.5.4,<2",
#     "tqdm>=4.60,<5",
#     "requests>=2.31,<3",
# ]
# ///
"""
SwinMSI: 4x super-resolution of your own MSI data, in one command.

    uv run swinmsi_sr.py mydata.imzML

The script finds the main ions in the file, reconstructs each ion image on a 4x finer
grid with the trained SwinMSI model, and writes the results into a new folder
"mydata_SwinMSI" next to the input file. No programming is needed; see
docs/USER_GUIDE.md for a step-by-step guide.

More examples
    uv run swinmsi_sr.py                                 choose the file in a window
    uv run swinmsi_sr.py mydata.imzML --mz 760.585 834.600     only these m/z values
    uv run swinmsi_sr.py mydata.imzML --mz-file my_ions.csv    m/z values from a file
    uv run swinmsi_sr.py mydata.imzML --top 200                the 200 main ions
    uv run swinmsi_sr.py highres.imzML --check                 test SwinMSI on your tissue
"""
import argparse
import csv
import datetime
import hashlib
import importlib.util
import math
import os
import platform
import re
import sys
import time
import traceback
import uuid
import warnings
from functools import reduce
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCALE = 4
WEIGHTS_REPO = "ZhihaoZhao/SwinMSI-weights"
WEIGHTS_FILE = "swinmsi_best.pth"
WEIGHTS_SHA256 = "f7bd76f3951537dcf020cd1e729f1bd9a3cc0a22464c355a4a88600f63b71519"
ISSUES_URL = "https://github.com/zhihaozhao98/SwinMSI/issues"
GUIDE_URL = "https://github.com/zhihaozhao98/SwinMSI/blob/main/docs/USER_GUIDE.md"

# Normalization constants of the trained model (config.py: NORM_HEADROOM_SCALE,
# CHANNEL_SQRT_HIGH_CLIP, MSI_ZERO_MASK_THRESHOLD). Do not change them.
HEADROOM = 0.9
HIGH_CLIP = 99.9
ZERO_THR = 1e-6

# Images with at most this many low-resolution pixels go through the network in one
# piece, as in the paper; larger ones are split into overlapping tiles.
WHOLE_IMAGE_MAX_PIXELS = 256 * 256
TILE, OVERLAP = 192, 32
NOISY = 0.2                 # an ion image is called noisy when its coherence() is below this value
MAX_PICTURES = 200


class UserError(Exception):
    """A problem the user can fix; shown without a Python traceback."""


# ----------------------------------------------------------------------------------
# Messages: printed on the screen and kept for log.txt
# ----------------------------------------------------------------------------------
LOG = []


def say(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


def warn(msg):
    say(f"  NOTE: {msg}")


def progress(iterable, desc, total=None):
    from tqdm import tqdm
    return tqdm(iterable, desc="  " + desc, total=total, ncols=78, leave=True, file=sys.stdout)


# ----------------------------------------------------------------------------------
# Step 1: open the imzML file
# ----------------------------------------------------------------------------------
def find_input(path):
    """Turn what the user typed (or dropped) into the path of one .imzML file."""
    p = Path(str(path).strip().strip('"').strip("'")).expanduser()
    if p.is_dir():
        found = sorted(f for f in p.iterdir() if f.suffix.lower() == ".imzml")
        if len(found) == 1:
            return found[0]
        if not found:
            raise UserError(f"There is no .imzML file in the folder {p}")
        raise UserError("The folder holds several .imzML files. Please give one of them:\n    "
                        + "\n    ".join(str(f) for f in found))
    if p.suffix.lower() == ".ibd":
        twin = [f for f in p.parent.glob("*") if f.suffix.lower() == ".imzml" and f.stem == p.stem]
        if twin:
            return twin[0]
        raise UserError("You gave the .ibd file, but the .imzML file with the same name is not "
                        f"next to it: {p.with_suffix('.imzML')}")
    if not p.exists():
        raise UserError(f"File not found: {p}\nPlease check the path. If it contains spaces, put it "
                        'in double quotes, e.g. "C:\\My data\\brain.imzML".')
    if p.suffix.lower() != ".imzml":
        raise UserError(f"{p.name} is not an imzML file. SwinMSI reads imzML (.imzML + .ibd).\n"
                        "Export the data as imzML from your instrument software, or convert it as\n"
                        f"described in the user guide: {GUIDE_URL}")
    return p


def check_files(path):
    """Look for the problems that most often stop an imzML file from opening."""
    ibd = [f for f in path.parent.glob("*") if f.suffix.lower() == ".ibd" and f.stem == path.stem]
    if not ibd:
        raise UserError(f"The file {path.stem}.ibd is missing.\nAn imzML dataset has two files with the "
                        f"same name: {path.stem}.imzML and {path.stem}.ibd.\nPlease put both of them "
                        "in the same folder.")
    with open(path, "rb") as f:
        head = f.read(65536).decode("latin-1")
    start = head.find("<run")
    header = head if start < 0 else head[:start]
    if "MS:1000574" in header:
        raise UserError("This imzML file is zlib-compressed, which is not supported.\n"
                        "Please export it again with compression switched off.")
    m = re.search(r'IMS:1000080"[^>]*value="\{?([0-9a-fA-F-]{32,36})\}?"', header)
    if m:
        with open(ibd[0], "rb") as f:
            if f.read(16).hex().lower() != m.group(1).replace("-", "").lower():
                warn("the .imzML and .ibd files carry different identifiers. If the images look "
                     "wrong,\n        check that both come from the same export.")
    return ibd[0]


class MSIFile:
    """An imzML file on a regular pixel grid."""

    def __init__(self, path, z=None):
        from pyimzml.ImzMLParser import ImzMLParser
        ibd = check_files(path)
        try:
            p = ImzMLParser(str(path))
        except Exception as e:
            raise UserError(f"The file could not be read as imzML ({type(e).__name__}: {e}).\n"
                            "It may be damaged or incompletely copied. Please export or copy it again.")
        self.path, self.p = path, p
        if not p.coordinates:
            raise UserError("The file contains no spectra.")
        need = max(
            max(o + n * np.dtype(p.mzPrecision).itemsize for o, n in zip(p.mzOffsets, p.mzLengths)),
            max(o + n * np.dtype(p.intensityPrecision).itemsize
                for o, n in zip(p.intensityOffsets, p.intensityLengths)))
        have = ibd.stat().st_size
        if have < need:
            raise UserError(f"The file {ibd.name} is incomplete: {have / 1e6:,.0f} MB found, at least "
                            f"{need / 1e6:,.0f} MB expected.\nPlease copy or upload it again.")

        xyz = np.asarray(p.coordinates, dtype=np.int64)
        keep = np.arange(len(xyz))
        zs = np.unique(xyz[:, 2])
        if len(zs) > 1:
            z = int(zs[0]) if z is None else z
            if z not in zs:
                raise UserError(f"There is no section z = {z}; this file holds z = {list(map(int, zs))}.")
            warn(f"the file holds {len(zs)} sections; section z = {z} is used (change it with --z).")
            keep = keep[xyz[:, 2] == z]
        self.index = keep
        self.x, step_x = self._grid(xyz[keep, 0])
        self.y, step_y = self._grid(xyz[keep, 1])
        self.h, self.w = int(self.y.max()) + 1, int(self.x.max()) + 1
        if step_x > 1 or step_y > 1:
            warn(f"pixel positions go in steps of {step_x} (x) and {step_y} (y); read as neighbouring pixels.")
        if self.h * self.w > 50 * len(keep):
            raise UserError(f"The {len(keep)} pixels are scattered over a {self.w} x {self.h} grid, so this "
                            "does not look like an image.\nPlease check the pixel positions in the imzML file.")
        self.mask = np.zeros((self.h, self.w), bool)
        self.mask[self.y, self.x] = True
        if self.mask.sum() < len(keep):
            warn(f"{len(keep) - int(self.mask.sum())} pixels share a position with another one; the last is kept.")
        size = [p.imzmldict.get(f"pixel size {a}") for a in "xy"]
        size = [float(s) if s else None for s in size]
        # older files give the area of a pixel (e.g. 8100 um2) instead of its width (90 um);
        # values below 0.5 um are placeholders or other units
        size = [math.sqrt(s) if s and s > 1000 else s for s in size]
        self.pixel_size = tuple(s if s and s >= 0.5 else None for s in size)
        if not self.pixel_size[1]:
            self.pixel_size = (self.pixel_size[0],) * 2
        self.continuous = len(set(p.mzOffsets)) == 1
        self._axis = None

    @staticmethod
    def _grid(v):
        """0-based grid index; also copes with positions in steps (2, 4, 6 ...) or in micrometres."""
        u = np.unique(v)
        step = reduce(math.gcd, np.diff(u).tolist()) if len(u) > 1 else 1
        return (v - u[0]) // step, step

    def __len__(self):
        return len(self.index)

    def spectrum(self, k):
        """m/z (ascending) and intensity (non-negative, finite) of the k-th pixel."""
        mz, it = self.p.getspectrum(int(self.index[k]))
        n = min(len(mz), len(it))
        it = np.array(it[:n], dtype=np.float64)
        np.nan_to_num(it, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.maximum(it, 0.0, out=it)
        if self.continuous:
            if self._axis is None:
                a = np.asarray(mz[:n], dtype=np.float64)
                o = np.argsort(a, kind="stable")
                self._axis = (a[o], None if np.array_equal(o, np.arange(n)) else o)
            a, o = self._axis
            return a, it if o is None else it[o]
        mz = np.asarray(mz[:n], dtype=np.float64)
        if n > 1 and np.any(np.diff(mz) < 0):
            o = np.argsort(mz, kind="stable")
            mz, it = mz[o], it[o]
        return mz, it

    def describe(self):
        s = f"{self.w} x {self.h} pixels"
        if self.pixel_size[0]:
            s += f", pixel size {self.pixel_size[0]:g} um (as written in the file)"
        missing = self.h * self.w - int(self.mask.sum())
        if missing:
            s += f", {len(self):,} of them measured"
        return s


# ----------------------------------------------------------------------------------
# Step 2: find the ions and extract their images
# ----------------------------------------------------------------------------------
def looks_like_profile(mz):
    """Profile spectra have evenly spaced m/z points, centroid spectra do not."""
    if len(mz) < 200:
        return False
    d = np.diff(mz)
    d = d[d > 0]
    if len(d) < 100:
        return False
    r = d[1:] / d[:-1]
    return float(np.mean((r > 0.7) & (r < 1.4))) > 0.6


def find_peaks_in(msi, n_candidates, ppm):
    """
    Candidate m/z values (strongest first) and the extraction half-width in ppm.

    The mean spectrum is built on a logarithmic m/z axis; the half-width is the full width
    at half maximum of its strongest peaks, so it adapts to the instrument.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks, peak_widths

    n = len(msi)
    sample = np.unique(np.linspace(0, n - 1, min(n, 4000)).astype(int))
    few = sample[:: max(1, len(sample) // 40)]
    probe = [msi.spectrum(k) for k in few]
    probe = [s for s in probe if len(s[0])]
    if not probe:
        raise UserError("The spectra that were tried are all empty.")
    profile = np.mean([looks_like_profile(s[0]) for s in probe]) > 0.5

    # A file that already is a list of ion images (one common, short m/z list): use it as it is.
    if msi.continuous and not profile and len(probe[0][0]) <= 5000:
        axis = probe[0][0]
        mean = np.zeros(len(axis))
        for k in progress(sample, "reading spectra"):
            mean += msi.spectrum(k)[1]
        if ppm is None:
            gap = np.min(np.diff(axis) / axis[:-1]) * 1e6 if len(axis) > 1 else 20.0
            ppm = float(np.clip(0.4 * gap, 0.01, 20.0))
        order = np.argsort(mean)[::-1]
        order = order[mean[order] > 0][:n_candidates]
        say(f"  The file is already a list of {len(axis)} ion images.")
        return axis[order], ppm

    bin_ppm = 5.0
    if profile:
        step = np.median([np.median(np.diff(s[0]) / s[0][:-1]) for s in probe if len(s[0]) > 1]) * 1e6
        bin_ppm = max(5.0, 2.0 * float(step))
    lo = min(float(s[0][0]) for s in probe) * 0.99
    hi = max(float(s[0][-1]) for s in probe) * 1.01
    lo = max(lo, 1.0)
    scale = 1.0 / math.log1p(bin_ppm * 1e-6)
    nbin = int(math.log(hi / lo) * scale) + 2
    total = np.zeros(nbin)
    for k in progress(sample, "reading spectra"):
        mz, it = msi.spectrum(k)
        if len(mz) == 0:
            continue
        ok = (it > 0) & (mz > lo) & (mz < hi)
        idx = (np.log(mz[ok] / lo) * scale).astype(np.int64)
        total += np.bincount(idx, weights=it[ok], minlength=nbin)[:nbin]
    if total.sum() <= 0:
        raise UserError("All spectra are empty (no intensity above zero).")

    sigma = 1.5
    smooth = gaussian_filter1d(total, sigma)
    peaks, prop = find_peaks(smooth, prominence=0)
    good = prop["prominences"] > 0.2 * smooth[peaks]
    peaks = peaks[good]
    if len(peaks) == 0:
        raise UserError("No peaks were found in the mean spectrum.")
    peaks = peaks[np.argsort(smooth[peaks])[::-1]]
    width = np.median(peak_widths(smooth, np.sort(peaks[:30]), rel_height=0.5)[0])
    fwhm = math.sqrt(max(width ** 2 - (2.355 * sigma) ** 2, 0.0)) * bin_ppm
    if ppm is None:
        ppm = float(np.clip(round(fwhm), 10, 150))

    # strongest first; a weaker peak inside the window of a stronger one is the same ion
    reach = max(1, int(round(1.5 * ppm / bin_ppm)))
    taken, chosen = np.zeros(nbin, bool), []
    for b in peaks:
        if taken[b]:
            continue
        chosen.append(b)
        taken[max(0, b - reach): b + reach + 1] = True
        if len(chosen) >= n_candidates:
            break
    centre = []
    r = max(1, int(round(ppm / bin_ppm)))
    for b in chosen:
        s = slice(max(0, b - r), b + r + 1)
        j = np.arange(nbin)[s]
        centre.append(lo * math.exp((np.average(j, weights=total[s] + 1e-30) + 0.5) / scale))
    say(f"  Spectra: {'profile' if profile else 'centroid'}; m/z window of an ion image: +/- {ppm:g} ppm")
    return np.array(centre), ppm


def extract_images(msi, mzs, ppm, desc="extracting ion images"):
    """Summed intensity within mz +/- ppm for every pixel -> array (n_ions, H, W)."""
    mzs = np.asarray(mzs, float)
    lo, hi = mzs * (1 - ppm * 1e-6), mzs * (1 + ppm * 1e-6)
    out = np.zeros((len(mzs), msi.h, msi.w), np.float32)
    cached = None
    for k in progress(range(len(msi)), desc):
        mz, it = msi.spectrum(k)
        if len(mz) == 0:
            continue
        if msi.continuous:
            if cached is None:
                cached = np.searchsorted(mz, lo, "left"), np.searchsorted(mz, hi, "right")
            a, b = cached
        else:
            a, b = np.searchsorted(mz, lo, "left"), np.searchsorted(mz, hi, "right")
        cs = np.concatenate(([0.0], np.cumsum(it)))
        out[:, msi.y[k], msi.x[k]] = cs[b] - cs[a]
    return out


def structure_score(img):
    """Ranking score of the paper: total intensity x share of the largest connected region."""
    from scipy import ndimage
    m = img > img.max() * 0.01
    n = int(m.sum())
    if n == 0:
        return 0.0
    lab, k = ndimage.label(m)
    return float(img.sum()) * np.bincount(lab.ravel())[1:].max() / n


def brighter_outside(imgs, mask):
    """
    True for ions that are clearly brighter along the edge of the measured area than inside it,
    i.e. background from the slide, matrix or solvent rather than from the tissue.
    """
    from scipy.ndimage import distance_transform_edt
    d = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    edge = mask & (d <= max(1, round(0.04 * min(mask.shape))))
    inside = mask & ~edge
    if not inside.any():
        return np.zeros(len(imgs), bool)
    return np.array([i[edge].mean() > 1.2 * i[inside].mean() for i in imgs])


def coherence(img, mask):
    """Correlation of neighbouring pixels inside the tissue: about 0 for noise, 0.4 to 0.9 for a usual image."""
    from scipy.ndimage import binary_erosion, gaussian_filter
    g = gaussian_filter(img, 2)
    tissue = binary_erosion((g > 0.3 * np.percentile(g[mask], 95)) & mask, iterations=2)
    for area in (tissue, mask):
        r = []
        for a, b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                     ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
            k = area[a] & area[b]
            x, y = np.sqrt(img[a][k]), np.sqrt(img[b][k])
            if k.sum() >= 50 and x.std() > 0 and y.std() > 0:
                r.append(np.corrcoef(x, y)[0, 1])
        if r:
            return float(np.mean(r))
    return 1.0                                            # too few pixels to tell


def read_mz_list(path):
    p = Path(path)
    if not p.exists():
        raise UserError(f"The m/z list was not found: {p}")
    if p.suffix.lower() == ".npy":
        vals = np.load(p).ravel().tolist()
    elif p.suffix.lower() in (".xls", ".xlsx"):
        raise UserError("Please save the Excel m/z list as CSV or text first (one m/z per line).")
    else:
        vals = []
        for line in p.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            m = re.match(r'\s*"?(\d+(?:\.\d+)?)"?\s*(?:[,;\t ].*)?$', line)
            if m:
                vals.append(float(m.group(1)))
    vals = [float(v) for v in vals if v > 0]
    if not vals:
        raise UserError(f"No m/z values were found in {p.name}. Write one m/z per line, in the first column.")
    return vals


def choose_ions(msi, args):
    """-> m/z values, ion images (n, H, W), extraction half-width in ppm."""
    wanted = list(args.mz or [])
    if args.mz_file:
        wanted += read_mz_list(args.mz_file)
    top = args.top
    room = int(2e9 // (msi.h * msi.w * 4))          # at most 2 GB of candidate images
    n_cand = min(max(4 * top, 200), room) if top > 0 else min(3000, room)
    cand, ppm = find_peaks_in(msi, max(n_cand, 1), args.ppm)

    if wanted:
        wanted = sorted(set(wanted))
        imgs = extract_images(msi, wanted, ppm)
        keep = [i for i in range(len(wanted)) if imgs[i].max() > ZERO_THR]
        for i in sorted(set(range(len(wanted))) - set(keep)):
            j = int(np.argmin(np.abs(cand - wanted[i])))
            warn(f"no signal at m/z {wanted[i]:.4f} +/- {ppm:g} ppm; the nearest main peak is m/z {cand[j]:.4f} "
                 f"({(cand[j] / wanted[i] - 1) * 1e6:+.0f} ppm away).")
        if not keep:
            raise UserError("None of the given m/z values has any signal.\nYour data may have a mass-calibration "
                            "offset: try a wider window, e.g. --ppm 100, or use the m/z values\nthat your "
                            "imaging software shows for this file.")
        return np.array(wanted)[keep], imgs[keep], ppm

    imgs = extract_images(msi, cand, ppm)
    score = np.array([structure_score(i) for i in imgs])
    order = np.argsort(score)[::-1]
    order = order[score[order] > 0]
    if len(order) == 0:
        raise UserError("No ion image with signal was found.")
    # tissue ions first, then noisy ions, then background ions
    rank = np.array([0 if coherence(i, msi.mask) >= NOISY else 1 for i in imgs])
    rank[brighter_outside(imgs, msi.mask)] = 2
    order = np.concatenate([order[rank[order] == g] for g in (0, 1, 2)])
    if top > 0:
        order = order[:top]
    return cand[order], imgs[order], ppm


# ----------------------------------------------------------------------------------
# Step 3: super-resolution
# ----------------------------------------------------------------------------------
def download(url, target, sha256):
    """Download a file with a progress bar; an interrupted download goes on where it stopped."""
    import requests
    from tqdm import tqdm
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    failed = 0
    while True:
        done = part.stat().st_size if part.exists() else 0
        try:
            headers = {"Accept-Encoding": "identity"}
            if done:
                headers["Range"] = f"bytes={done}-"
            with requests.get(url, headers=headers, stream=True, timeout=30) as r:
                if r.status_code == 416:            # nothing left to download
                    break
                r.raise_for_status()
                if r.status_code != 206:
                    done = 0                        # the server sends the file from the start
                total = done + int(r.headers.get("Content-Length", 0))
                with open(part, "ab" if done else "wb") as f, \
                        tqdm(desc="  downloading", initial=done, total=total or None, unit="B", unit_scale=True,
                             ncols=78, file=sys.stdout) as bar:
                    for block in r.iter_content(1 << 16):
                        f.write(block)
                        bar.update(len(block))
            if part.stat().st_size >= total:
                break
            raise requests.ConnectionError("incomplete")
        except requests.RequestException as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            moved_on = part.exists() and part.stat().st_size > done
            failed = 0 if moved_on else failed + 1
            if failed >= 5 or (status is not None and 400 <= status < 500 and status != 429):
                raise
            say("  The connection was interrupted; trying again ...")
            time.sleep(3)
    h = hashlib.sha256()
    with open(part, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != sha256:
        part.unlink()
        raise ValueError("checksum")
    os.replace(part, target)


def get_weights(path):
    if path:
        if not Path(path).exists():
            raise UserError(f"The weights file was not found: {path}")
        return path
    local = HERE / "weights" / WEIGHTS_FILE
    if local.exists():
        return str(local)
    say("  Downloading the trained model (160 MB, only the first time) ...")
    host = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    try:
        download(f"{host}/{WEIGHTS_REPO}/resolve/main/{WEIGHTS_FILE}", local, WEIGHTS_SHA256)
    except Exception as e:
        raise UserError("The trained model could not be downloaded "
                        f"({type(e).__name__}).\nPlease check the internet connection and start SwinMSI again, "
                        "or download the file with a browser from\n"
                        f"    https://huggingface.co/{WEIGHTS_REPO}/blob/main/{WEIGHTS_FILE}\n"
                        f"and save it as\n    {local}")
    return str(local)


class SwinMSI:
    """The trained SwinMSI model (SwinIR backbone + pixel-space residual, 4x)."""

    def __init__(self, weights=None, device="auto"):
        import torch
        self.torch = torch
        spec = importlib.util.spec_from_file_location("swinmsi_swinir", HERE / "models" / "swinir.py")
        if spec is None or not (HERE / "models" / "swinir.py").exists():
            raise UserError("The folder 'models' is missing. Please keep swinmsi_sr.py inside the SwinMSI folder.")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        net = mod.swinir_classical_x4(in_chans=1, img_size=64, upscale=SCALE)
        path = get_weights(weights)
        try:
            ck = torch.load(path, map_location="cpu", weights_only=True)
            sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
            sd = {k: v for k, v in sd.items() if k not in ("global_sqrt_max", "global_max_intensity")}
            net.load_state_dict(sd, strict=True)
        except Exception as e:
            raise UserError(f"The model file {path} could not be loaded ({type(e).__name__}).\n"
                            "It may be incomplete: delete it and run the script again.")
        net.use_input_residual = True               # parameter-free residual to the bicubic input
        self.net = net.eval()
        for q in self.net.parameters():
            q.requires_grad_(False)

        want = device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.device = torch.device(device)
            self.net.to(self.device)
            with torch.no_grad():
                self.net(torch.zeros(1, 1, 16, 16, device=self.device))
        except Exception as e:
            if device == "cpu" or want != "auto":
                raise UserError(f"The device '{device}' cannot be used ({str(e).splitlines()[0][:120]}).\n"
                                "Run the script again with --device cpu.")
            warn(f"the graphics card cannot be used ({type(e).__name__}); using the processor instead.")
            self.device = torch.device("cpu")
            self.net.to(self.device)
        self.whole_max = WHOLE_IMAGE_MAX_PIXELS
        self.tile = TILE

    def describe(self):
        if self.device.type == "cuda":
            return f"graphics card ({self.torch.cuda.get_device_name(0)})"
        if self.device.type == "cpu":
            return "processor (CPU)"
        return str(self.device)

    def _forward(self, x):
        with self.torch.no_grad():
            return self.net(x.to(self.device)).float().cpu()

    def _tiled(self, x):
        """Overlapping tiles, blended with a linear ramp."""
        torch = self.torch
        _, _, h, w = x.shape
        t, o, s = self.tile, OVERLAP, SCALE

        def starts(n):
            return [0] if n <= t else sorted(set(list(range(0, n - t, t - o)) + [n - t]))

        ramp = torch.minimum(torch.arange(1, t * s + 1), torch.arange(t * s, 0, -1)).float().clamp(max=o * s)
        out = torch.zeros(x.shape[0], 1, h * s, w * s)
        norm = torch.zeros(1, 1, h * s, w * s)
        for y0 in starts(h):
            for x0 in starts(w):
                p = x[:, :, y0:y0 + t, x0:x0 + t]
                y = self._forward(p)
                win = ramp[: y.shape[2], None] * ramp[None, : y.shape[3]]
                out[:, :, y0 * s:y0 * s + y.shape[2], x0 * s:x0 * s + y.shape[3]] += y * win
                norm[:, :, y0 * s:y0 * s + y.shape[2], x0 * s:x0 * s + y.shape[3]] += win
        return out / norm

    def _run(self, x):
        """Forward pass that steps down to smaller pieces when memory runs out."""
        torch = self.torch
        while True:
            try:
                if x.shape[2] * x.shape[3] <= self.whole_max:
                    return self._forward(x)
                return self._tiled(x)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() and "not enough memory" not in str(e).lower():
                    raise
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                if x.shape[0] > 1:
                    half = x.shape[0] // 2
                    return torch.cat([self._run(x[:half]), self._run(x[half:])])
                if x.shape[2] * x.shape[3] <= self.whole_max:
                    self.whole_max = 0
                elif self.tile > 64:
                    self.tile //= 2
                else:
                    raise UserError("There is not enough memory for this image. Close other programs and try "
                                    "again, or run with --device cpu.")

    def upscale(self, imgs):
        """(n, H, W) low-resolution ion images -> (n, 4H, 4W), each normalized on its own."""
        torch = self.torch
        n, h, w = imgs.shape
        out = np.zeros((n, h * SCALE, w * SCALE), np.float32)
        batch = int(np.clip(60000 // (h * w), 1, 8))
        if self.device.type == "cpu":
            batch = 1
        bar = progress(range(0, n, batch), "super-resolution")
        for i in bar:
            xs, smax = [], []
            for img in imgs[i:i + batch]:
                v = img[img > ZERO_THR]
                top = float(np.percentile(v, HIGH_CLIP)) if v.size else 1.0
                sm = math.sqrt(max(top, ZERO_THR))
                x = torch.sqrt(torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)))
                xs.append(torch.clamp(x / (sm + 1e-8) * HEADROOM * 2 - 1, -1, 1))
                smax.append(sm / HEADROOM)
            y = self._run(torch.stack(xs)[:, None])
            for j, sm in enumerate(smax):
                z = torch.clamp((y[j, 0] + 1) * 0.5, min=0) * sm
                out[i + j] = (z * z).numpy()
        return out


# ----------------------------------------------------------------------------------
# Step 4: write the results
# ----------------------------------------------------------------------------------
IMZML_HEAD = """<?xml version="1.0" encoding="ISO-8859-1"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://psi.hupo.org/ms/mzml http://psidev.info/files/ms/mzML/xsd/mzML1.1.0_idx.xsd" version="1.1">
  <cvList count="3">
    <cv id="MS" fullName="Proteomics Standards Initiative Mass Spectrometry Ontology" version="1.3.1" URI="http://psidev.info/ms/mzML/psi-ms.obo"/>
    <cv id="UO" fullName="Unit Ontology" version="1.15" URI="http://obo.cvs.sourceforge.net/obo/obo/ontology/phenotype/unit.obo"/>
    <cv id="IMS" fullName="Imaging MS Ontology" version="0.9.1" URI="http://www.maldi-msi.org/download/imzml/imagingMS.obo"/>
  </cvList>
  <fileDescription>
    <fileContent>
      <cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/>
      <cvParam cvRef="IMS" accession="IMS:1000080" name="universally unique identifier" value="{{{uuid}}}"/>
      <cvParam cvRef="IMS" accession="IMS:1000091" name="ibd SHA-1" value="{sha1}"/>
      <cvParam cvRef="IMS" accession="IMS:1000030" name="continuous" value=""/>
    </fileContent>
  </fileDescription>
  <referenceableParamGroupList count="4">
    <referenceableParamGroup id="mzArray">
      <cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>
      <cvParam cvRef="MS" accession="MS:1000514" name="m/z array" value="" unitCvRef="MS" unitAccession="MS:1000040" unitName="m/z"/>
      <cvParam cvRef="IMS" accession="IMS:1000101" name="external data" value="true"/>
      <cvParam cvRef="MS" accession="MS:1000523" name="64-bit float" value=""/>
    </referenceableParamGroup>
    <referenceableParamGroup id="intensityArray">
      <cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>
      <cvParam cvRef="MS" accession="MS:1000515" name="intensity array" value="" unitCvRef="MS" unitAccession="MS:1000131" unitName="number of counts"/>
      <cvParam cvRef="IMS" accession="IMS:1000101" name="external data" value="true"/>
      <cvParam cvRef="MS" accession="MS:1000521" name="32-bit float" value=""/>
    </referenceableParamGroup>
    <referenceableParamGroup id="scan1">
      <cvParam cvRef="MS" accession="MS:1000093" name="increasing m/z scan" value=""/>
    </referenceableParamGroup>
    <referenceableParamGroup id="spectrum1">
      <cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/>
      <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>
      <cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum" value=""/>
{polarity}    </referenceableParamGroup>
  </referenceableParamGroupList>
  <softwareList count="1">
    <software id="SwinMSI" version="1.0.0">
      <cvParam cvRef="MS" accession="MS:1000799" name="custom unreleased software tool" value="SwinMSI"/>
    </software>
  </softwareList>
  <scanSettingsList count="1">
    <scanSettings id="scanSettings1">
      <cvParam cvRef="IMS" accession="IMS:1000401" name="top down" value=""/>
      <cvParam cvRef="IMS" accession="IMS:1000413" name="flyback" value=""/>
      <cvParam cvRef="IMS" accession="IMS:1000480" name="horizontal line scan" value=""/>
      <cvParam cvRef="IMS" accession="IMS:1000491" name="linescan left right" value=""/>
      <cvParam cvRef="IMS" accession="IMS:1000042" name="max count of pixels x" value="{nx}"/>
      <cvParam cvRef="IMS" accession="IMS:1000043" name="max count of pixels y" value="{ny}"/>
{pixel}    </scanSettings>
  </scanSettingsList>
  <instrumentConfigurationList count="1">
    <instrumentConfiguration id="IC1"/>
  </instrumentConfigurationList>
  <dataProcessingList count="1">
    <dataProcessing id="SwinMSI_x4">
      <processingMethod order="0" softwareRef="SwinMSI">
        <cvParam cvRef="MS" accession="MS:1000543" name="data processing action" value="SwinMSI 4x super-resolution"/>
      </processingMethod>
    </dataProcessing>
  </dataProcessingList>
  <run defaultInstrumentConfigurationRef="IC1" id="SwinMSI">
    <spectrumList count="{n}" defaultDataProcessingRef="SwinMSI_x4">
"""
IMZML_SPECTRUM = """      <spectrum defaultArrayLength="0" id="spectrum={i1}" index="{i}">
        <referenceableParamGroupRef ref="spectrum1"/>
        <cvParam cvRef="MS" accession="MS:1000285" name="total ion current" value="{tic:.6g}"/>
        <scanList count="1">
          <cvParam cvRef="MS" accession="MS:1000795" name="no combination" value=""/>
          <scan instrumentConfigurationRef="IC1">
            <referenceableParamGroupRef ref="scan1"/>
            <cvParam cvRef="IMS" accession="IMS:1000050" name="position x" value="{x}"/>
            <cvParam cvRef="IMS" accession="IMS:1000051" name="position y" value="{y}"/>
          </scan>
        </scanList>
        <binaryDataArrayList count="2">
          <binaryDataArray encodedLength="0">
            <referenceableParamGroupRef ref="mzArray"/>
            <cvParam cvRef="IMS" accession="IMS:1000102" name="external offset" value="16"/>
            <cvParam cvRef="IMS" accession="IMS:1000103" name="external array length" value="{c}"/>
            <cvParam cvRef="IMS" accession="IMS:1000104" name="external encoded length" value="{c8}"/>
            <binary/>
          </binaryDataArray>
          <binaryDataArray encodedLength="0">
            <referenceableParamGroupRef ref="intensityArray"/>
            <cvParam cvRef="IMS" accession="IMS:1000102" name="external offset" value="{off}"/>
            <cvParam cvRef="IMS" accession="IMS:1000103" name="external array length" value="{c}"/>
            <cvParam cvRef="IMS" accession="IMS:1000104" name="external encoded length" value="{c4}"/>
            <binary/>
          </binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
"""


def write_imzml(stem, mzs, imgs, mask, pixel_size=(None, None), polarity=None):
    """Write (n_ions, H, W) images as a continuous imzML file; only pixels inside mask are stored."""
    order = np.argsort(mzs)
    mz = np.asarray(mzs, np.float64)[order]
    imgs = imgs[order]
    ys, xs = np.nonzero(mask)
    uid, sha, c = uuid.uuid4(), hashlib.sha1(), len(mz)
    base = 16 + 8 * c
    tic = np.zeros(len(ys))
    with open(f"{stem}.ibd", "wb") as f:
        for block in (uid.bytes, mz.astype("<f8").tobytes()):
            f.write(block)
            sha.update(block)
        step = max(1, int(2e8 // (4 * c)))
        for a in range(0, len(ys), step):
            s = imgs[:, ys[a:a + step], xs[a:a + step]].T.astype("<f4")
            tic[a:a + step] = s.sum(1)
            block = s.tobytes()
            f.write(block)
            sha.update(block)
    pix = ""
    if pixel_size[0]:
        um = 'unitCvRef="UO" unitAccession="UO:0000017" unitName="micrometer"'
        for acc, name, v in (("IMS:1000044", "max dimension x", pixel_size[0] * mask.shape[1]),
                             ("IMS:1000045", "max dimension y", pixel_size[1] * mask.shape[0]),
                             ("IMS:1000046", "pixel size (x)", pixel_size[0]),
                             ("IMS:1000047", "pixel size y", pixel_size[1])):
            pix += f'      <cvParam cvRef="IMS" accession="{acc}" name="{name}" value="{v:g}" {um}/>\n'
    pol = {"positive": ("MS:1000130", "positive scan"), "negative": ("MS:1000129", "negative scan")}.get(polarity)
    pol = f'      <cvParam cvRef="MS" accession="{pol[0]}" name="{pol[1]}" value=""/>\n' if pol else ""
    with open(f"{stem}.imzML", "w", encoding="latin-1", newline="\n") as f:
        f.write(IMZML_HEAD.format(uuid=uid, sha1=sha.hexdigest().upper(), polarity=pol, pixel=pix,
                                  nx=mask.shape[1], ny=mask.shape[0], n=len(ys)))
        one = "".join(line.strip() for line in IMZML_SPECTRUM.splitlines()) + "\n"      # keeps the file small
        for i, (y, x) in enumerate(zip(ys.tolist(), xs.tolist())):
            f.write(one.format(i=i, i1=i + 1, tic=tic[i], x=x + 1, y=y + 1, c=c, c4=4 * c, c8=8 * c,
                               off=base + 4 * c * i))
        f.write("    </spectrumList>\n  </run>\n</mzML>\n")


def draw(path, rows, titles):
    """rows = [(label, [image, ...]), ...]; every image is drawn pixel by pixel, without smoothing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = len(titles)
    h, w = rows[0][1][-1].shape
    pw = 3.4
    ph = float(np.clip(pw * h / w, 0.9, 6.0))
    fig, ax = plt.subplots(len(rows), ncol, squeeze=False, dpi=200, layout="constrained",
                           figsize=(pw * ncol + 0.3, (ph + 0.3) * len(rows) + 0.3))
    for r, (label, ims) in enumerate(rows):
        for c, im in enumerate(ims):
            a = ax[r][c]
            # one intensity scale for the whole row, so the panels can be compared
            vmax = max(float(np.percentile(ims[-1], 99.5)), float(ims[-1].max()) * 1e-3, 1e-12)
            a.imshow(im, cmap="hot", vmin=0, vmax=vmax, interpolation="nearest", aspect="equal",
                     extent=(0, w, h, 0))
            a.set_xticks([])
            a.set_yticks([])
            if c == 0:
                a.set_ylabel(label, fontsize=9)
            if r == 0:
                a.set_title(titles[c], fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ----------------------------------------------------------------------------------
# --check: how well does SwinMSI work on this tissue?
# ----------------------------------------------------------------------------------
def quality(ref, img):
    """PSNR (dB), SSIM and Pearson r after scaling by the 99th percentile of the reference (as in the paper)."""
    from scipy.ndimage import gaussian_filter
    p = float(np.percentile(ref, 99)) or float(ref.max())
    a = np.clip(ref / p, 0, 1).astype(np.float64)
    b = np.clip(img / p, 0, 1).astype(np.float64)
    psnr = 10 * math.log10(1.0 / max(float(np.mean((a - b) ** 2)), 1e-12))

    def g(v):
        return gaussian_filter(v, 1.5, truncate=3.34)[5:-5, 5:-5]

    ma, mb = g(a), g(b)
    va, vb, cab = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = float(np.mean((2 * ma * mb + c1) * (2 * cab + c2) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))))
    r = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    return psnr, ssim, r


def run_check(msi, mzs, imgs, model, out, args):
    from scipy.ndimage import gaussian_filter
    from skimage.transform import resize
    h, w = msi.h // SCALE * SCALE, msi.w // SCALE * SCALE
    if min(h, w) < 64:
        raise UserError("--check needs an image of at least 64 x 64 pixels.")
    hr = imgs[:, :h, :w]
    # same low-resolution simulation as in the paper (preprocess/make_lr_pairs.py)
    lr = np.stack([np.clip(resize(gaussian_filter(i, 1.0, mode="reflect"), (h // SCALE, w // SCALE), order=3,
                                  mode="reflect", anti_aliasing=False, preserve_range=True), 0, None)
                   for i in hr]).astype(np.float32)
    say("")
    say("Step 3 of 4: reconstructing a simulated low-resolution copy of your image")
    sr = model.upscale(lr)
    bic = np.stack([np.clip(resize(i, (h, w), order=3, mode="reflect", anti_aliasing=False,
                                   preserve_range=True), 0, None) for i in lr]).astype(np.float32)
    q = np.array([[*quality(hr[i], sr[i]), *quality(hr[i], bic[i])] for i in range(len(mzs))])
    say("")
    say("Step 4 of 4: writing the results")
    write_csv(out / "check.csv",
              ["m/z", "PSNR_SwinMSI_dB", "PSNR_bicubic_dB", "SSIM_SwinMSI", "SSIM_bicubic", "r_SwinMSI", "r_bicubic"],
              [[f"{mzs[i]:.4f}", f"{r[0]:.2f}", f"{r[3]:.2f}", f"{r[1]:.4f}", f"{r[4]:.4f}", f"{r[2]:.4f}",
                f"{r[5]:.4f}"] for i, r in enumerate(q)])
    n = min(6, len(mzs))
    draw(out / "overview.png", [(f"m/z {mzs[i]:.3f}", [lr[i], bic[i], sr[i], hr[i]]) for i in range(n)],
         ["simulated low resolution", "bicubic interpolation", "SwinMSI", "your measurement"])
    m = q.mean(0)
    say("")
    say(f"Result of the check (mean of {len(mzs)} ions, compared with your measurement):")
    say("                    SwinMSI    bicubic interpolation")
    say(f"    PSNR (dB)       {m[0]:7.2f}    {m[3]:7.2f}")
    say(f"    SSIM            {m[1]:7.3f}    {m[4]:7.3f}")
    say(f"    correlation r   {m[2]:7.3f}    {m[5]:7.3f}")
    say(f"    SwinMSI is better in PSNR for {int((q[:, 0] > q[:, 3]).sum())} and in SSIM for "
        f"{int((q[:, 1] > q[:, 4]).sum())} of the {len(mzs)} ions.")
    if m[0] > m[3] and m[1] > m[4]:
        say("    SwinMSI reproduces this tissue better than interpolation does.")
    elif m[0] < m[3] and m[1] < m[4]:
        say("    On this tissue SwinMSI is not better than interpolation. Please treat the fine detail in its")
        say("    images with care, or retrain the model on your tissue type (see the user guide).")
    else:
        say("    The measures disagree; please look at overview.png and compare the structures you care about.")
    return [("overview.png", "low resolution | bicubic | SwinMSI | your measurement"),
            ("check.csv", "the figures for every ion")]


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
def parse_args(argv):
    ap = argparse.ArgumentParser(prog="swinmsi_sr.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", help="the .imzML file (its .ibd file must be in the same folder)")
    ap.add_argument("--mz", type=float, nargs="+", metavar="MZ", help="reconstruct only these m/z values")
    ap.add_argument("--mz-file", metavar="FILE", help="text or CSV file with one m/z per line (first column)")
    ap.add_argument("--top", type=int, default=50, metavar="N",
                    help="number of main ions to reconstruct when no m/z is given (default 50; 0 = all, at most 3000)")
    ap.add_argument("--ppm", type=float, help="m/z window, +/- ppm (default: estimated from your data)")
    ap.add_argument("--out", metavar="FOLDER", help="results folder (default: <input name>_SwinMSI)")
    ap.add_argument("--check", action="store_true",
                    help="test mode for a HIGH-resolution file: simulate a 4x coarser image, reconstruct it, "
                         "and compare it with your measurement")
    ap.add_argument("--no-imzml", action="store_true", help="write the pictures only, no imzML file")
    ap.add_argument("--z", type=int, help="section number, for files that hold several sections")
    ap.add_argument("--device", default="auto", help="auto (default), cuda, mps or cpu")
    ap.add_argument("--weights", metavar="FILE", help="other trained weights (default: the published SwinMSI model)")
    a = ap.parse_args(argv)
    if a.top < 0:
        ap.error("--top must be 0 or larger")
    if a.ppm is not None and a.ppm <= 0:
        ap.error("--ppm must be larger than 0")
    return a


def ask_for_file():
    try:
        import tkinter
        from tkinter import filedialog
        root = tkinter.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        f = filedialog.askopenfilename(title="SwinMSI: choose your imzML file",
                                       filetypes=[("imzML files", "*.imzML *.imzml"), ("All files", "*.*")])
        root.destroy()
        return f
    except Exception:
        raise UserError("Please give the path of your file, e.g.\n    uv run swinmsi_sr.py mydata.imzML")


def run(args):
    t0 = time.time()
    if not args.input:
        args.input = ask_for_file()
        if not args.input:
            raise UserError("No file was chosen.")
    path = find_input(args.input).resolve()
    out = Path(args.out).expanduser().resolve() if args.out else path.parent / (
        path.stem + ("_SwinMSI_check" if args.check else "_SwinMSI"))
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "log.txt").write_text("", encoding="utf-8")
    except OSError as e:
        raise UserError(f"The results folder cannot be written ({e}).\nChoose another one with --out FOLDER.")
    args._out = out

    say(f"SwinMSI 4x super-resolution   {datetime.datetime.now():%Y-%m-%d %H:%M}")
    say("")
    say(f"Step 1 of 4: opening {path.name}")
    msi = MSIFile(path, args.z)
    say(f"  Image: {msi.describe()}")
    if min(msi.h, msi.w) < 16:
        raise UserError(f"The image is only {msi.w} x {msi.h} pixels; SwinMSI needs at least 16 x 16.")
    if min(msi.h, msi.w) < 32:
        warn("the image is very small, so there is little structure for the model to work with.")
    px, py = msi.pixel_size
    if px and py and abs(px - py) > 0.01 * max(px, py):
        warn(f"the pixels are not square ({px:g} x {py:g} um); the pictures are drawn with square pixels.")

    say("")
    say("Step 2 of 4: finding the main ions and their images")
    mzs, imgs, ppm = choose_ions(msi, args)
    say(f"  Ions to reconstruct: {len(mzs)} (m/z {mzs.min():.3f} to {mzs.max():.3f})")
    if np.median([coherence(i, msi.mask) for i in imgs[:20]]) < NOISY:
        warn("neighbouring pixels of these ion images are hardly related: the signal is mostly noise, or the\n"
             "        structures are smaller than your pixels. Super-resolution cannot restore what was not measured.")

    if args.check:
        model = SwinMSI(args.weights, args.device)
        say(f"  Running on: {model.describe()}")
        files = run_check(msi, mzs, imgs, model, out, args)
    else:
        say("")
        say(f"Step 3 of 4: super-resolution ({msi.w} x {msi.h} -> {msi.w * SCALE} x {msi.h * SCALE} pixels)")
        model = SwinMSI(args.weights, args.device)
        say(f"  Running on: {model.describe()}")
        sr = model.upscale(imgs)
        mask = np.repeat(np.repeat(msi.mask, SCALE, 0), SCALE, 1)
        sr *= mask

        say("")
        say("Step 4 of 4: writing the results")
        pic = out / "ion_images"
        pic.mkdir(exist_ok=True)
        for old in pic.glob("*.png"):                     # pictures of an earlier run
            old.unlink()
        titles = ["your data", "SwinMSI"]
        n = min(6, len(mzs))
        draw(out / "overview.png", [(f"m/z {mzs[i]:.3f}", [imgs[i], sr[i]]) for i in range(n)], titles)
        if len(mzs) > MAX_PICTURES:
            warn(f"pictures are drawn for the first {MAX_PICTURES} of the {len(mzs)} ions.")
        for i in progress(range(min(len(mzs), MAX_PICTURES)), "drawing ion images"):
            draw(pic / f"{i + 1:03d}_mz{mzs[i]:.4f}.png", [(f"m/z {mzs[i]:.4f}", [imgs[i], sr[i]])], titles)
        m4 = msi.mask
        write_csv(out / "ions.csv", ["rank", "m/z", "mean_intensity_input", "mean_intensity_SwinMSI", "picture"],
                  [[i + 1, f"{mzs[i]:.5f}", f"{imgs[i][m4].mean():.6g}", f"{sr[i][mask].mean():.6g}",
                    f"ion_images/{i + 1:03d}_mz{mzs[i]:.4f}.png" if i < MAX_PICTURES else ""] for i in range(len(mzs))])
        files = [("overview.png", "your data and the SwinMSI result side by side, main ions"),
                 ("ion_images", "one picture per ion"),
                 ("ions.csv", "list of the ions (opens in Excel)")]
        if not args.no_imzml:
            stem = out / f"{path.stem}_SwinMSI_x4"
            size = tuple(s / SCALE if s else None for s in msi.pixel_size)
            write_imzml(stem, mzs, sr, mask, size, msi.p.polarity)
            files.append((f"{stem.name}.imzML / .ibd", "the result, for imzML software (SCiLS Lab, MSiReader, Cardinal ...)"))

    say("")
    say(f"Finished in {time.time() - t0:.0f} s. The results are in the folder")
    say(f"    {out}")
    for name, what in files:
        say(f"    - {name}: {what}")


def save_log(args, extra=""):
    out = getattr(args, "_out", None)
    if out is None:
        return None
    try:
        import pyimzml
        info = [f"python {platform.python_version()} on {platform.platform()}",
                f"numpy {np.__version__}, pyimzml {getattr(pyimzml, '__version__', '?')}"]
        if "torch" in sys.modules:
            info.append(f"torch {sys.modules['torch'].__version__}")
        text = "\n".join(LOG + ["", "command: " + " ".join(sys.argv[1:])] + info) + ("\n\n" + extra if extra else "\n")
        (out / "log.txt").write_text(text, encoding="utf-8")
        return out / "log.txt"
    except Exception:
        return None


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace")
    warnings.filterwarnings("ignore", module="pyimzml")
    LOG.clear()
    args = parse_args(argv)
    try:
        run(args)
        save_log(args)
        return 0
    except UserError as e:
        say("")
        say("SwinMSI stopped: " + str(e))
        save_log(args)
        return 1
    except KeyboardInterrupt:
        say("\nStopped.")
        return 130
    except Exception as e:
        tb = traceback.format_exc()
        say("")
        say(f"SwinMSI stopped because of an unexpected error: {type(e).__name__}: {e}")
        log = save_log(args, tb)
        if log:
            say(f"Please send the file {log}")
            say(f"to us: {ISSUES_URL}")
        else:
            say(tb)
            say(f"Please report this text to us: {ISSUES_URL}")
        return 2


if __name__ == "__main__":
    sys.exit(main())

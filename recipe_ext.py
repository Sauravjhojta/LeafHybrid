"""Five candidate additions to the training recipe (16 November; screened against the final model, 41a-41e).
Every function is used only when its recipe key is set, so models without these keys are unchanged.

  xsrc      (A) two-way cross-source background exchange: a lab leaf gets a REAL field background cut from a training
                field photo (its own leaves blurred away with the field mask), a field leaf gets a lab-style background
                (a PlantVillage photo with its leaf filled by the background colour). Training datasets only, no target data.
  swapcons  (B) swap consistency: every image is seen twice per step, once with a new background (and the other active
                edits) and once unchanged; loss += lambda * Jensen-Shannon divergence between the two predictions.
  labrel    (C) source-aware label reliability: after the head-only phase, each training image's pooled feature is compared
                with the images of the OTHER training datasets (k nearest neighbours); the share of neighbours with the
                same label is the reliability of that (dataset, class) label. Its cross-entropy is weighted by it.
  lestrans  (D) lesion transplant: the discoloured lesion pixels of a diseased leaf (label-free colour proxy) are pasted
                onto a healthy leaf of the same crop from the training set; the label stays the disease.
  leaffda   (E) leaf-only Fourier style transfer: the low-frequency amplitude spectrum of a leaf from ANOTHER training
                dataset replaces the leaf's own (Yang & Soatto's FDA), restricted to the leaf mask; phase is kept.
"""
import numpy as np
from PIL import Image, ImageFilter, ImageChops

MAX_SIDE = 512          # edits work on images shrunk to this size (the network sees 224 x 224 after cropping)


def shrink(im, m=None):
    if max(im.size) <= MAX_SIDE:
        return im, m
    s = MAX_SIDE / max(im.size)
    size = (max(8, int(im.width * s)), max(8, int(im.height * s)))
    return im.resize(size, Image.BILINEAR), (m.resize(size, Image.NEAREST) if m is not None else None)


def rgb2lab(rgb):
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lesion_proxy(im, m, de=22.0):
    """Discoloured leaf pixels (CIE76 distance > de from the median colour of the clearly green leaf pixels). bool array."""
    a = np.asarray(im, np.float32) / 255; L = np.asarray(m) > 127
    hsv = np.asarray(im.convert('HSV'), np.float32)
    green = L & (hsv[..., 0] > 40) & (hsv[..., 0] < 120) & (hsv[..., 1] > 50)
    if green.sum() < 50 or L.sum() < 200:
        return None
    lab = rgb2lab(a); ref = np.median(lab[green], 0)
    les = (np.sqrt(((lab - ref) ** 2).sum(-1)) > de) & L & (lab[..., 0] > 25)     # very dark pixels are shadows or holes
    les = np.asarray(Image.fromarray(les.astype(np.uint8) * 255).filter(ImageFilter.MedianFilter(5))) > 127
    return les


# ---------------------------------------------------------------- (A) cross-source background exchange
def real_background(size, path, mpath, kind):
    """kind 'field': a training field photo with its own leaves blurred away; kind 'lab': a PlantVillage photo with its leaf
    filled by its background colour (+ fine noise). Random crop of 50-100 %, light blur so no lesion of another class stays
    readable."""
    im = Image.open(path).convert('RGB'); m = Image.open(mpath).convert('L').resize(im.size, Image.NEAREST)
    im, m = shrink(im, m)
    W, H = im.size; s = np.random.uniform(0.5, 1.0)
    cw, ch = max(8, int(W * s)), max(8, int(H * s)); x0, y0 = np.random.randint(0, W - cw + 1), np.random.randint(0, H - ch + 1)
    im, m = im.crop((x0, y0, x0 + cw, y0 + ch)), m.crop((x0, y0, x0 + cw, y0 + ch))
    md = m.filter(ImageFilter.MaxFilter(9))
    if kind == 'field':
        filled = im.filter(ImageFilter.GaussianBlur(14))
    else:
        a = np.asarray(im, np.float32); bgpx = a[np.asarray(md) < 128]
        col = np.median(bgpx, 0) if len(bgpx) > 50 else np.array([200, 200, 200], np.float32)
        filled = Image.fromarray((col + np.random.normal(0, 4, a.shape)).clip(0, 255).astype(np.uint8))
    out = Image.composite(filled, im, md.filter(ImageFilter.GaussianBlur(3)))
    return out.resize(size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(np.random.uniform(1.5, 4)))


# ---------------------------------------------------------------- (D) lesion transplant
def transplant(im_d, m_d, im_r, m_r):
    """Pastes the lesion pixels of donor (im_d, m_d) onto the leaf of recipient (im_r, m_r), aligned by the leaf centres.
    Returns (image, recipient mask) or None when the donor shows no lesion."""
    im_r, m_r = shrink(im_r, m_r)
    im_d = im_d.resize(im_r.size, Image.BILINEAR); m_d = m_d.resize(im_r.size, Image.NEAREST)
    les = lesion_proxy(im_d, m_d)
    if les is None:
        return None
    Ld, Lr = np.asarray(m_d) > 127, np.asarray(m_r) > 127
    if les.sum() < 0.005 * max(1, Ld.sum()) or Lr.sum() < 200:
        return None
    cy_d, cx_d = np.argwhere(Ld).mean(0); cy_r, cx_r = np.argwhere(Lr).mean(0)
    dx, dy = int(round(cx_r - cx_d)), int(round(cy_r - cy_d))
    donor = ImageChops.offset(im_d, dx, dy)
    lm = ImageChops.offset(Image.fromarray(les.astype(np.uint8) * 255), dx, dy)
    paste = Image.fromarray(((np.asarray(lm) > 127) & Lr).astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(1))
    return Image.composite(donor, im_r, paste), m_r


# ---------------------------------------------------------------- (E) leaf-only Fourier style transfer
def leaf_fda(im, m, ref, ref_m, beta=None):
    """Low-frequency amplitude of the reference LEAF replaces that of this leaf (Fourier domain adaptation), leaf pixels only.
    Both images have their non-leaf pixels filled with their own mean leaf colour first, so the background colour of the
    reference (e.g. grey lab paper) does not leak into the style."""
    im, m = shrink(im, m)
    ref = ref.convert('RGB').resize(im.size, Image.BILINEAR); ref_m = ref_m.convert('L').resize(im.size, Image.NEAREST)
    beta = np.random.uniform(0.005, 0.02) if beta is None else beta
    a, b = np.asarray(im, np.float32), np.asarray(ref, np.float32)
    La, Lb = np.asarray(m) > 127, np.asarray(ref_m) > 127
    if La.sum() < 200 or Lb.sum() < 200:
        return im, m
    a = np.where(La[..., None], a, a[La].mean(0)); b = np.where(Lb[..., None], b, b[Lb].mean(0))
    H, W = a.shape[:2]; r = max(1, int(min(H, W) * beta))
    Fa = np.fft.fftshift(np.fft.fft2(a, axes=(0, 1)), axes=(0, 1)); Fb = np.fft.fftshift(np.fft.fft2(b, axes=(0, 1)), axes=(0, 1))
    A, P = np.abs(Fa), np.angle(Fa)
    cy, cx = H // 2, W // 2
    A[cy - r:cy + r + 1, cx - r:cx + r + 1] = np.abs(Fb)[cy - r:cy + r + 1, cx - r:cx + r + 1]
    out = np.real(np.fft.ifft2(np.fft.ifftshift(A * np.exp(1j * P), axes=(0, 1)), axes=(0, 1))).clip(0, 255).astype(np.uint8)
    return Image.composite(Image.fromarray(out), im, m.filter(ImageFilter.GaussianBlur(1.5))), m


# ---------------------------------------------------------------- (C) label reliability
def label_reliability(Z, y, dom, k=10, floor=0.25):
    """Z: N x D pooled features (L2-normalised inside), y: class, dom: training dataset. For every image, the k nearest
    neighbours among images of OTHER datasets; agreement = share with the same class. Returns {(dom, cls): weight} with
    weight = agreement / median agreement, clipped to [floor, 1]; (dom, cls) whose class is absent from the other
    datasets get weight 1 (nothing to compare with). Also returns the raw agreement table for the log."""
    import torch
    Z = torch.nn.functional.normalize(torch.as_tensor(Z, dtype=torch.float32), dim=1)
    y, dom = np.asarray(y), np.asarray(dom)
    agree = {}
    for d in np.unique(dom):
        q, o = np.where(dom == d)[0], np.where(dom != d)[0]
        if not len(o):
            continue
        S = Z[q] @ Z[o].T
        nn_ = S.topk(min(k, len(o)), dim=1).indices.numpy()
        hit = (y[o][nn_] == y[q][:, None]).mean(1)
        for c in np.unique(y[q]):
            if (y[o] == c).any():
                agree[(int(d), int(c))] = float(hit[y[q] == c].mean())
    if not agree:
        return {}, {}
    med = np.median(list(agree.values()))
    w = {key: float(np.clip(v / max(med, 1e-6), floor, 1.0)) for key, v in agree.items()}
    return w, agree

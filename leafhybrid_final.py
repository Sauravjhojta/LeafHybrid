#!/usr/bin/env python
"""LeafHybrid: the final architecture of the paper, in one self-contained file.

This file contains only what the final model (LeafHybrid-11M-B-LESCROP, 10.81M parameters) uses. It is a clean copy of
the relevant parts of leafhead.py (which also holds every ablation and alternative that was tested) and loads the
trained checkpoints of the final model directly: the parameter names are the same.

    photo 224x224
      -> conv stem + MBConv stage (pretrained TinyViT-11M)             56x56x64
      -> lesion block 1 (ours, zero-initialized residual)  -> MixStyle (training only)
      -> attention stage 1 (x2)                                         28x28x128
      -> lesion block 2 (ours)                             -> MixStyle (training only)
      -> attention stage 2 (x6)                                         14x14x256  = f14
      -> attention stage 3 (x2)                                         7x7x448    = f7
    head:
      h7  = leaf-weighted mean of f7   (7x7 leaf scorer, supervised by leaf masks in training)
      h14 = lesion-focused pooling of f14:
              w_i  = sigmoid(g(f_i))                 14x14 leaf scorer (detached here)
              fbar = sum_i w_i f_i / sum_i w_i       mean leaf token
              d_i  = 1 - cos(f_i, fbar)              deviation from the leaf's own mean
              a_i  = w_i * softmax_i(tau d_i + r_i)  tau = 5 fixed, r_i zero-initialized learned score
              h14  = sum_i a_i f_i / sum_i a_i
      z   = LN(h7) + U LN(h14)                       U zero-initialized; in training the U-branch is switched off
                                                     for 30% of the images (branch dropout)
      log P(class) = log P(crop of class) + log P(class | crop)     crop -> disease head

Every new layer that feeds the classifier starts at zero, so the untrained model equals the pretrained backbone.

Inputs: B x 3 x 224 x 224, ImageNet normalization -> logits (normalized log-probabilities over the classes).
Training input: B x 4 x H x W (RGB + leaf mask in [0, 1], or -1 everywhere when the image has no mask)
             -> (logits, per-image leaf-mask loss, per-image 'has a mask' flag); total loss = CE + 0.5 * mask loss.

Usage:
    model = load_checkpoint('results/LeafHybrid-11M-B-LESCROP/checkpoints/<run>.pt')
    probs = model(images).softmax(1)

Self-test against the original code:  python leafhybrid_final.py [checkpoint.pt]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

TIMM_NAME = 'tiny_vit_11m_224.dist_in22k_ft_in1k'
TAU = 5.0             # lesion temperature, fixed in advance
BRANCH_DROPOUT = 0.3  # chance per training image that the 14x14 branch is off
LEAF_LAMBDA = 0.5     # weight of the leaf-mask loss (used by the training loop)


class LesionBlock(nn.Module):
    """Multi-scale residual block: GroupNorm -> {1x1, dw3x3+1x1, dw5x5+1x1, avgpool3x3+1x1} -> concat -> GELU ->
    zero-initialized 1x1 conv, added to the input. GroupNorm has no running statistics."""
    def __init__(self, c):
        super().__init__()
        q = c // 4
        self.norm = nn.GroupNorm(1, c)
        self.b1 = nn.Conv2d(c, q, 1)
        self.b3 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c), nn.Conv2d(c, q, 1))
        self.b5 = nn.Sequential(nn.Conv2d(c, c, 5, padding=2, groups=c), nn.Conv2d(c, q, 1))
        self.bp = nn.Sequential(nn.AvgPool2d(3, stride=1, padding=1), nn.Conv2d(c, q, 1))
        self.act = nn.GELU()
        self.fuse = nn.Conv2d(4 * q, c, 1)
        nn.init.zeros_(self.fuse.weight); nn.init.zeros_(self.fuse.bias)

    def forward(self, x):
        y = self.norm(x)
        y = torch.cat([self.b1(y), self.b3(y), self.b5(y), self.bp(y)], 1)
        return x + self.fuse(self.act(y))


def scorer(c):
    """Per-token score: GroupNorm -> 1x1 conv (c/4) -> GELU -> zero-initialized 1x1 conv to one channel."""
    s = nn.Sequential(nn.GroupNorm(1, c), nn.Conv2d(c, c // 4, 1), nn.GELU(), nn.Conv2d(c // 4, 1, 1))
    nn.init.zeros_(s[-1].weight); nn.init.zeros_(s[-1].bias)
    return s


class LeafHybrid(nn.Module):
    def __init__(self, classes, pretrained=True):
        """classes: class names 'Crop__disease' (the crop is the part before the first '__')."""
        super().__init__()
        self.backbone = timm.create_model(TIMM_NAME, pretrained=pretrained, num_classes=len(classes), drop_path_rate=0.0)
        c7 = self.backbone.num_features                                   # 448
        c56, c28, c14 = [f['num_chs'] for f in self.backbone.feature_info][:3]   # 64, 128, 256
        self.ms_blocks = nn.ModuleList([LesionBlock(c56), LesionBlock(c28)])
        self.scorer = scorer(c7)            # 7x7 leaf scorer
        self.scorer3 = scorer(c14)          # 14x14 leaf scorer
        self.scorer_les = scorer(c14)       # learned correction r_i of the lesion score
        self.norm3 = nn.LayerNorm(c14)
        self.proj3 = nn.Linear(c14, c7)     # U, zero-initialized
        nn.init.zeros_(self.proj3.weight); nn.init.zeros_(self.proj3.bias)
        crops = sorted({k.split('__')[0] for k in classes})
        self.crop_fc = nn.Linear(c7, len(crops))
        nn.init.zeros_(self.crop_fc.weight); nn.init.zeros_(self.crop_fc.bias)
        self.register_buffer('cls2crop', torch.tensor([crops.index(k.split('__')[0]) for k in classes]), persistent=False)
        self.classes, self.crops = list(classes), crops

    # ---------------------------------------------------------------- backbone with lesion blocks and MixStyle
    def mixstyle(self, x, p=0.5, alpha=0.1):
        """Training only: with probability p, mix each image's channel mean/std with another image's (Zhou et al., 2021)."""
        if not self.training or torch.rand(1).item() > p or x.shape[0] < 2:
            return x
        xf = x.float()
        mu = xf.mean((2, 3), keepdim=True).detach()
        sig = (xf.var((2, 3), keepdim=True) + 1e-6).sqrt().detach()
        lam = torch.distributions.Beta(alpha, alpha).sample((x.shape[0], 1, 1, 1)).to(x.device)
        perm = torch.randperm(x.shape[0], device=x.device)
        mu2, sig2 = lam * mu + (1 - lam) * mu[perm], lam * sig + (1 - lam) * sig[perm]
        return (((xf - mu) / sig) * sig2 + mu2).to(x.dtype)

    def features(self, x):
        b = self.backbone
        x = b.stages[0](b.patch_embed(x))                 # 56x56
        x = self.mixstyle(self.ms_blocks[0](x))
        x = b.stages[1](x)                                # 28x28
        x = self.mixstyle(self.ms_blocks[1](x))
        f14 = b.stages[2](x)                              # 14x14
        return f14, b.stages[3](f14)                      # 7x7

    # ---------------------------------------------------------------- head
    @staticmethod
    def leaf_pool(f, s):
        w = torch.sigmoid(s.float())
        return ((f.float() * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True).clamp_min(1e-6)).to(f.dtype)

    def lesion_weights(self, f, s_leaf):
        """a_i of lesion-focused pooling (B x 1 x 14 x 14); also the explanation map."""
        w = torch.sigmoid(s_leaf.float()).detach()
        ff = f.float()
        mean = (ff * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True).clamp_min(1e-6)
        dev = 1 - F.cosine_similarity(ff, mean, dim=1).unsqueeze(1)
        e = (TAU * dev + self.scorer_les(f).float()).flatten(1)
        return (w.flatten(1) * torch.softmax(e, 1)).view_as(w)

    def crop_disease(self, logits, z):
        """log P(class) = log P(crop of class) + log P(class | crop)."""
        L = logits.float()
        M = F.one_hot(self.cls2crop, len(self.crops)).T.bool()                    # crops x classes
        lse = torch.stack([torch.logsumexp(L.masked_fill(~M[k], float('-inf')), 1) for k in range(M.shape[0])], 1)
        within = L - lse[:, self.cls2crop]
        crop = F.log_softmax(self.crop_fc(z.float()), 1)[:, self.cls2crop]
        return (within + crop).to(logits.dtype)

    def _forward(self, x):
        f14, f7 = self.features(x)
        s7, s14 = self.scorer(f7), self.scorer3(f14)
        p7 = self.leaf_pool(f7, s7)
        a = self.lesion_weights(f14, s14)
        ff = f14.float()
        p14 = ((ff * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True).clamp_min(1e-8)).to(f14.dtype)
        head = self.backbone.head
        h = head.flatten(head.norm(head.global_pool(p7)))                      # LN(h7)
        h14 = self.proj3(self.norm3(p14.flatten(1).float())).to(h.dtype)       # U LN(h14)
        if self.training:                                                     # branch dropout
            h14 = h14 * (torch.rand(h14.shape[0], 1, device=h14.device) >= BRANCH_DROPOUT).to(h14.dtype)
        z = head.drop(head.pre_logits(h + h14))
        return self.crop_disease(head.fc(z), z), [s14, s7]

    def forward(self, x):
        if x.shape[1] == 3:
            return self._forward(x)[0]
        m = x[:, 3:].float()                                                  # leaf mask (training)
        logits, ss = self._forward(x[:, :3])
        valid = (m.flatten(1).min(1).values >= 0).float()
        bce = 0.0
        for s in ss:                                                          # mean over the two scorers
            target = F.adaptive_avg_pool2d(m.clamp(0, 1), s.shape[-2:])       # leaf share of each patch
            bce = bce + F.binary_cross_entropy_with_logits(s.float(), target, reduction='none').mean((1, 2, 3)) / len(ss)
        return logits, bce * valid, valid

    @torch.no_grad()
    def explain(self, x, size=None):
        """Lesion-pooling weights a_i (B x 1 x 14 x 14), optionally upsampled to `size`."""
        f14, _ = self.features(x[:, :3])
        a = self.lesion_weights(f14, self.scorer3(f14))
        return F.interpolate(a, size=size, mode='bilinear', align_corners=False) if size else a


def load_checkpoint(path, device='cpu'):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = LeafHybrid(ck['classes'], pretrained=False)
    model.load_state_dict({k: v.float() for k, v in ck['state_dict'].items()})
    return model.to(device).eval()


if __name__ == '__main__':
    import sys, glob
    import leafhead
    path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob('results/LeafHybrid-11M-B-LESCROP/checkpoints/*lodo_plantdoc__s42.pt'))[0]
    new = load_checkpoint(path)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    recipe = {'aug': 'strong', 'bg': 0.4, 'bg_field': 'v3', 'bn': 'frozen', 'leaf': 'pool', 'leaf_scales': 2, 'ms': 1,
              'fuse_drop': 0.3, 'mixstyle': 1, 'lesion14': 5.0, 'crophead': 1}
    old = leafhead.wrap_recipe(timm.create_model(TIMM_NAME, pretrained=False, num_classes=len(ck['classes']), drop_path_rate=0.0), recipe, 1, 2)
    sp = sorted({c.split('__')[0] for c in ck['classes']})
    old.set_crop_map([sp.index(c.split('__')[0]) for c in ck['classes']])
    old.load_state_dict({k: v.float() for k, v in ck['state_dict'].items()}); old.eval()
    torch.manual_seed(0)
    x = torch.randn(4, 3, 224, 224)
    m = torch.cat([torch.rand(3, 1, 224, 224), -torch.ones(1, 1, 224, 224)])
    with torch.no_grad():
        a, b = new(x), old(x)
        la, ba, va = new(torch.cat([x, m], 1)); lb, bb, vb = old(torch.cat([x, m], 1))
        ea = new.explain(x)
    print('checkpoint', path.split('/')[-1])
    print('parameters %.3fM' % (sum(p.numel() for p in new.parameters()) / 1e6))
    print('max |logit difference|', (a - b).abs().max().item(), '| mask loss difference', (ba - bb).abs().max().item())
    print('same predictions', bool((a.argmax(1) == b.argmax(1)).all()), '| lesion map', tuple(ea.shape))

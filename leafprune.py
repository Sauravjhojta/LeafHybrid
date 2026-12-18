#!/usr/bin/env python
"""LeafPrune-ViT: leaf-aware token pruning for a timm VisionTransformer (DeiT-S / DeiT-Ti).

    blocks 1..K on all patch tokens
      -> scorer (small MLP) rates every patch token: leaf (1) or background (0)
         score='mask' : trained with the free leaf masks (BCE on the leaf fraction of each 16x16 patch)  <- novelty
         score='attn' : no scorer, CLS attention of block K (EViT, unsupervised ablation)
      -> keep the top `keep` share of patch tokens; the others are merged into one token (fuse='merge',
         score-weighted mean) or dropped (fuse='drop')
    blocks K+1..12 on CLS + kept tokens (+ merged token)   -> less compute
    head on (CLS + mean of kept tokens) / 2

Leaf masks reach the model as a 4th input channel during training (JointTF): values in [0, 1] = leaf share of the
pixel, -1 = no mask for this image (ignored by the loss). Eval inputs are plain 3-channel images.
After every forward: .aux_loss (scorer loss or None), .last_keep (B, k patch indices, row-major on the patch grid),
.last_scores (B, N) for the kept-token maps of the interpretability step.

    python leafprune.py          # self-test on CPU: shapes, keep=1 == plain ViT, loss/backward, GMACs
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LeafPruneViT(nn.Module):
    def __init__(self, vit, prune_after=4, keep=0.5, score='mask', fuse='merge'):
        super().__init__()
        assert score in ('mask', 'attn') and fuse in ('merge', 'drop') and 0 < keep <= 1
        assert 1 <= prune_after <= len(vit.blocks)
        self.vit, self.K, self.keep, self.score, self.fuse = vit, prune_after, keep, score, fuse
        self.npre = getattr(vit, 'num_prefix_tokens', 1)
        self.grid = tuple(vit.patch_embed.grid_size)
        self.patch = vit.patch_embed.patch_size[0]
        d = vit.embed_dim
        self.scorer = (nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 4), nn.GELU(), nn.Linear(d // 4, 1))
                       if score == 'mask' else None)
        # timm helpers (resolve_data_config, efficiency.py) read these
        self.pretrained_cfg = getattr(vit, 'pretrained_cfg', {})
        self.default_cfg = self.pretrained_cfg
        self.num_classes = vit.num_classes
        self.aux_loss = self.last_keep = self.last_scores = None

    # ---- the parts that are new (not pretrained): trained alone in phase 1, head lr in phase 2
    def get_classifier(self):
        return nn.ModuleList([m for m in (self.vit.head, self.scorer) if m is not None])

    def n_keep(self, n):
        return max(1, int(round(self.keep * n)))

    def leaf_target(self, mask):
        """(B, 1, H, W) mask channel -> (B, N) leaf share per patch, (B,) True where the image has a mask."""
        valid = mask.flatten(1).amin(1) >= 0
        t = F.avg_pool2d(mask.clamp(min=0), self.patch)            # (B, 1, gh, gw)
        return t.flatten(1), valid

    def cls_attention(self, blk, x):
        """EViT score: attention of CLS to each patch token in block `blk` (mean over heads)."""
        a = blk.attn
        y = blk.norm1(x)
        B, N, _ = y.shape
        qkv = a.qkv(y).reshape(B, N, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
        q, k = a.q_norm(qkv[0]), a.k_norm(qkv[1])
        att = ((q[:, :, :1] * a.scale) @ k.transpose(-2, -1)).softmax(-1)  # (B, heads, 1, N)
        return att.mean(1)[:, 0, self.npre:]                               # (B, N_patch)

    def forward(self, x):
        v = self.vit
        mask = None
        if x.shape[1] == 4:
            x, mask = x[:, :3], x[:, 3:]
        t = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
        for blk in v.blocks[:self.K - 1]:
            t = blk(t)
        if self.score == 'attn':
            s = self.cls_attention(v.blocks[self.K - 1], t).float().log()   # log: softmax over pruned = attn share
        t = v.blocks[self.K - 1](t)
        pre, pt = t[:, :self.npre], t[:, self.npre:]
        if self.score == 'mask':
            s = self.scorer(pt).squeeze(-1).float()                # (B, N) leaf logits

        self.aux_loss = None
        if mask is not None and self.scorer is not None and self.training:
            tgt, valid = self.leaf_target(mask.float())
            if valid.any():
                self.aux_loss = F.binary_cross_entropy_with_logits(s[valid], tgt[valid])

        B, N, D = pt.shape
        k = self.n_keep(N)
        if k < N:
            order = s.argsort(1, descending=True)
            keep_idx, drop_idx = order[:, :k], order[:, k:]
            kept = pt.gather(1, keep_idx[..., None].expand(-1, -1, D))
            parts = [pre, kept]
            if self.fuse == 'merge':
                dropped = pt.gather(1, drop_idx[..., None].expand(-1, -1, D))
                w = s.gather(1, drop_idx).softmax(1).to(pt.dtype)  # score-weighted mean of the pruned tokens
                parts.append((w[..., None] * dropped).sum(1, keepdim=True))
            t = torch.cat(parts, 1)
        else:
            keep_idx = torch.arange(N, device=x.device).expand(B, -1)
        self.last_keep, self.last_scores = keep_idx.detach(), s.detach()

        for blk in v.blocks[self.K:]:
            t = blk(t)
        t = v.norm(t)
        feat = (t[:, 0] + t[:, self.npre:self.npre + k].mean(1)) / 2
        return v.head(v.head_drop(v.fc_norm(feat)))


class JointTF:
    """Training transform for (image, mask): the same random crop and flips on both, photometric aug on the image
    only. Returns a 4-channel tensor: normalized RGB + mask in [0, 1] (or -1 everywhere when mask is None)."""
    def __init__(self, size, scale, photo, ratio=(3 / 4, 4 / 3)):
        self.size, self.scale, self.ratio, self.photo = size, scale, ratio, photo

    def __call__(self, im, m=None):
        import random
        import torchvision.transforms as T
        import torchvision.transforms.functional as TF
        from PIL import Image
        if m is not None and m.size != im.size:
            m = m.resize(im.size, Image.BILINEAR)
        i, j, h, w = T.RandomResizedCrop.get_params(im, self.scale, self.ratio)
        hf, vf = random.random() < 0.5, random.random() < 0.5
        im = TF.resized_crop(im, i, j, h, w, [self.size, self.size], antialias=True)
        if hf: im = TF.hflip(im)
        if vf: im = TF.vflip(im)
        x = self.photo(im)
        if m is None:
            mt = torch.full((1, self.size, self.size), -1.0)
        else:
            m = TF.resized_crop(m, i, j, h, w, [self.size, self.size], antialias=True)   # 'L' image, soft edges
            if hf: m = TF.hflip(m)
            if vf: m = TF.vflip(m)
            mt = TF.to_tensor(m)
        return torch.cat([x, mt], 0)


def wrap(vit, recipe):
    """recipe keys: prune (keep share, e.g. 0.5), prune_after (block, default 4), prune_score ('mask'|'attn'),
    prune_fuse ('merge'|'drop')."""
    return LeafPruneViT(vit, prune_after=int(recipe.get('prune_after', 4)), keep=float(recipe['prune']),
                        score=recipe.get('prune_score', 'mask'), fuse=recipe.get('prune_fuse', 'merge'))


# ============================================================================================================
def _selftest():
    import timm
    from torch.utils.flop_counter import FlopCounterMode
    torch.manual_seed(0)

    def gmacs(m, x):
        with FlopCounterMode(display=False) as fc:
            m(x)
        return fc.get_total_flops() / 2 / 1e9

    for name in ['deit_small_patch16_224', 'deit_tiny_patch16_224']:
        vit = timm.create_model(name, pretrained=False, num_classes=38).eval()
        x = torch.randn(2, 3, 224, 224)

        # 1) keep everything: CLS features must equal the plain ViT (blocks are permutation-equivariant)
        lp = LeafPruneViT(vit, prune_after=4, keep=1.0).eval()
        with torch.no_grad():
            ref = vit.forward_features(x)[:, 0]
            t = vit.norm_pre(vit.patch_drop(vit._pos_embed(vit.patch_embed(x))))
            lp(x)
            out = vit.norm(vit.blocks(t))[:, 0]
        assert torch.allclose(ref, out, atol=1e-5)
        # same check through the pruning path with the token order shuffled by the scorer
        lp.scorer[-1].bias.data.normal_(); lp.scorer[-1].weight.data.normal_()
        feats = {}
        h = vit.norm.register_forward_hook(lambda m, i, o: feats.__setitem__('cls', o[:, 0]))
        with torch.no_grad():
            lp(x)
        h.remove()
        assert torch.allclose(ref, feats['cls'], atol=1e-4), (ref - feats['cls']).abs().max()

        base = gmacs(vit, x[:1])
        print(f'{name}: params {sum(p.numel() for p in vit.parameters()) / 1e6:.1f}M, plain {base:.2f} GMACs')
        for score in ['mask', 'attn']:
            for fuse in ['merge', 'drop']:
                for K, keep in [(4, 0.5), (4, 0.7), (3, 0.5)]:
                    lp = LeafPruneViT(vit, prune_after=K, keep=keep, score=score, fuse=fuse).train()
                    x4 = torch.cat([x, torch.rand(2, 1, 224, 224)], 1)
                    x4[1, 3] = -1                                     # second image has no mask
                    y = lp(x4)
                    assert y.shape == (2, 38) and lp.last_keep.shape == (2, round(keep * 196))
                    loss = F.cross_entropy(y, torch.tensor([0, 1])) + (lp.aux_loss if lp.aux_loss is not None else 0)
                    loss.backward()
                    if score == 'mask':
                        assert lp.aux_loss is not None and lp.scorer[-1].weight.grad is not None
                    lp.zero_grad(); lp.eval()
                    g = gmacs(lp, x[:1])
                    extra = sum(p.numel() for p in lp.scorer.parameters()) / 1e3 if lp.scorer is not None else 0
                    print(f'   score={score:4s} fuse={fuse:5s} K={K} keep={keep}: {g:.2f} GMACs '
                          f'({100 * (1 - g / base):.0f}% less), scorer +{extra:.0f}k params')
    print('self-test passed')


if __name__ == '__main__':
    _selftest()

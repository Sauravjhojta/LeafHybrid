#!/usr/bin/env python
"""Leaf-aware head for CNN-Transformer hybrids (step 3 of the proposed model, 2026-11-11).

The backbone (TinyViT: MBConv stage + three attention stages) ends in a 7 x 7 map of tokens that the stock head
averages with equal weights, background tokens included. Here a small scorer predicts for every token the share of
its patch that is leaf; it is supervised with the leaf masks that already exist for the background swap (lab rule
for PlantVillage, mask v3 for the field photos), so the labels are free. The tokens are then pooled with these
scores as weights, so the classifier reads leaf tokens and the score map is a built-in explanation.

    logits = fc(norm( sum_i w_i f_i / sum_i w_i )),   w_i = sigmoid(scorer(f_i))
    loss   = CE + LEAF_LAMBDA * BCE(scorer(f_i), leaf share of patch i)      (images with a mask only)

The scorer's last layer starts at zero, so w_i = 0.5 for every token and the model starts exactly as the pretrained
backbone with average pooling. Masks are needed for training only; inference takes a plain RGB image and costs one
1x1-conv scorer more than the backbone (TinyViT-11M: +51k parameters, +0.003 GMACs).

modes (recipe leaf=...):
    pool   supervised scorer + leaf-weighted pooling                      (proposed)
    aux    supervised scorer, plain average pooling                       (ablation: is it the pooling or the extra loss?)
    attn   leaf-weighted pooling, scorer trained by the class loss only   (ablation: are the masks needed?)

Self-test (CPU, no data):  python leafhead.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ('pool', 'aux', 'attn', 'none')


class MultiScaleBlock(nn.Module):
    """Multi-scale lesion block (the Inception idea of PlantXViT, made light): four parallel branches with receptive
    fields 1x1, 3x3, 5x5 and a 3x3 average pool see a spot at several sizes; a 1x1 convolution fuses them and the
    result is added to the input. The fusing layer starts at zero, so the block starts as the identity and the
    pretrained stages around it are undisturbed. No BatchNorm (GroupNorm), so it has no running statistics."""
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


def _scorer(c):
    s = nn.Sequential(nn.GroupNorm(1, c), nn.Conv2d(c, c // 4, 1), nn.GELU(), nn.Conv2d(c // 4, 1, 1))
    nn.init.zeros_(s[-1].weight); nn.init.zeros_(s[-1].bias)
    return s


class LeafHeadNet(nn.Module):
    """Hybrid backbone (conv stem + MBConv stage + 3 attention stages, pretrained) with our additions:
        ms=True     multi-scale lesion blocks after the two high-resolution stages (56x56 and 28x28)
        mode        leaf-aware head (see the module docstring); 'none' = stock average pooling
        scales=2    the head reads two scales: tokens of the 14x14 stage and of the 7x7 stage, each with its own
                    leaf scorer and leaf-weighted pooling; the 14x14 vector is added through a zero-initialized
                    projection. scales=1 = 7x7 only.
    Every new layer that feeds the classifier starts at zero, so the model starts as the pretrained backbone."""
    def __init__(self, backbone, mode='pool', scales=1, ms=False, species=0, prune=None, prune_after=1, prune_score='leaf',
                 fuse_drop=0.0, coc=False, mixstyle=False, dann=0, lesion14=0.0, crophead=False, lespool='dev'):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'leaf mode {mode!r}: use one of {MODES}')
        head = getattr(backbone, 'head', None)
        if not (hasattr(backbone, 'forward_features') and hasattr(head, 'global_pool') and hasattr(head, 'fc')):
            raise ValueError('leaf head needs a backbone with a B x C x H x W feature map and a pool-norm-fc head (TinyViT)')
        self.backbone, self.mode, self.scales, self.ms = backbone, mode, int(scales), bool(ms)
        c = backbone.num_features
        if mode != 'none':
            self.scorer = _scorer(c)
        self.species = int(species or 0)
        self.sp_logits = None
        self.prune = float(prune) if prune else 0.0        # share of the 14x14 tokens kept in the pruned blocks
        self.prune_after, self.prune_score = int(prune_after), prune_score
        # step 7 (training only, no inference cost):
        self.fuse_drop = float(fuse_drop or 0.0)   # chance per image that the 14x14 branch of the head is switched off
        self.coc = bool(coc)                       # channel-orthogonal loss on the final map (Gui et al. 2021) -> coc_loss
        self.mixstyle = mixstyle if mixstyle == 'leaf' else bool(mixstyle)   # MixStyle after the 56x56 and 28x28 stages (Zhou et al., ICLR 2021); 'leaf': statistics from leaf pixels only
        self.lesion14 = float(lesion14 or 0.0)     # step 10: lesion-deviation pooling of the 14x14 tokens, temperature tau (see _pool14)
        self.crophead = bool(crophead)             # step 10: hierarchical head, P(class) = P(crop) * P(class | crop), see set_crop_map
        # crophead='hilead' (baseline, Nalwanga et al.): crop classifier + one disease classifier per crop (= the class layer
        # restricted to that crop), trained with CE(crop) + CE(disease, head of the TRUE crop only) (self.hl, read by the
        # training loop), hard routing at test time (self.hard = True: only the predicted crop's classes can win)
        self.hilead = crophead == 'hilead'
        self.hard = False
        self.hl = None
        # lespool: how the 14x14 tokens are weighted inside the leaf. 'dev' (ours): deviation from the mean leaf token;
        # 'abmil': attention-based MIL pooling (Ilse et al., ICML 2018), a_i = w_i softmax(u^T tanh(V f_i));
        # 'cam': class-activation pooling, a_i = w_i softmax(max_c classifier logit of token i) (CAM-weighted, no new parameters)
        self.lespool = lespool or 'dev'
        if self.lespool not in ('dev', 'abmil', 'cam'):
            raise ValueError('lespool: dev | abmil | cam')
        self._mask = None                          # training: leaf mask of the batch (4th input channel), for mixstyle='leaf'
        self.coc_loss = None
        self.dann = int(dann or 0)                 # number of training datasets (>= 2): adversarial alignment, see _dann
        self.dann_logits = None
        if self.prune and not (0 < self.prune < 1 and prune_score in ('leaf', 'rand')):
            raise ValueError('prune: keep share in (0, 1), prune_score leaf | rand')
        if self.scales == 2 or self.ms or self.species or self.prune or self.mixstyle or self.dann >= 2:
            chs = [f['num_chs'] for f in backbone.feature_info]          # channels after each of the 4 stages
            if len(backbone.stages) != 4 or chs[-1] != c:
                raise ValueError('multi-scale options need a 4-stage backbone (TinyViT)')
        if self.ms:
            self.ms_blocks = nn.ModuleList([MultiScaleBlock(chs[0]), MultiScaleBlock(chs[1])])
        if self.prune:        # leaf-guided token pruning inside the 14x14 stage (see _stage3_pruned)
            if not 0 <= self.prune_after < len(backbone.stages[2].blocks):
                raise ValueError('prune_after: number of 14x14 blocks that still see every token')
            if self.prune_score == 'leaf':
                self.scorer_p = _scorer(chs[2])
        if self.dann >= 2:    # training only: "which training dataset is this from?" at two granularities
            self.dom_tok = nn.Sequential(nn.Conv2d(chs[2], 128, 1), nn.GroupNorm(8, 128), nn.ReLU(inplace=True),
                                         nn.Conv2d(128, self.dann, 1))                      # every 14x14 token
            self.dom_img = nn.Sequential(nn.Linear(c, 256), nn.ReLU(inplace=True), nn.Linear(256, self.dann))   # image
        if self.species:      # training-only auxiliary task: crop species from the 14x14 stage (Gui et al. 2021)
            self.sp_head = nn.Linear(chs[2], self.species)
        if self.lesion14:
            if self.scales != 2:
                raise ValueError('lesion14 needs the two-scale head')
            if self.lespool == 'dev':
                self.scorer_les = _scorer(chs[2])      # zero-initialized residual lesion score on the 14x14 tokens
            elif self.lespool == 'abmil':
                self.att_les = nn.Sequential(nn.Conv2d(chs[2], 128, 1), nn.Tanh(), nn.Conv2d(128, 1, 1))
                nn.init.zeros_(self.att_les[2].weight); nn.init.zeros_(self.att_les[2].bias)   # starts as leaf-weighted mean
        if self.crophead:
            self.crop_fc = nn.Linear(c, 1)              # resized to the number of crops by set_crop_map
        if self.scales == 2:
            if mode != 'none':
                self.scorer3 = _scorer(chs[2])
            self.norm3 = nn.LayerNorm(chs[2])
            self.proj3 = nn.Linear(chs[2], c)
            nn.init.zeros_(self.proj3.weight); nn.init.zeros_(self.proj3.bias)

    def get_classifier(self):
        """Head modules (trained alone in phase 1, head learning rate in phase 2): class layer, scorers, scale fusion."""
        h = self.backbone.get_classifier()
        out = list(h) if isinstance(h, (tuple, list)) else [h]
        out += [m for m in (getattr(self, n, None) for n in ('scorer', 'scorer3', 'norm3', 'proj3', 'sp_head', 'scorer_p', 'dom_tok', 'dom_img', 'scorer_les', 'att_les', 'crop_fc')) if m is not None]
        return out

    def fast_modules(self):
        """New layers inside the backbone: frozen in phase 1 like the backbone, head learning rate in phase 2."""
        return list(self.ms_blocks) if self.ms else []

    def _features(self, x):
        b = self.backbone
        self.sp_score = None
        if not self.ms and self.scales == 1 and not self.species and not self.prune and not self.mixstyle and self.dann < 2:
            return None, b.forward_features(x)
        x = b.stages[0](b.patch_embed(x))                  # conv stem + MBConv stage, 56 x 56
        if self.ms:
            x = self.ms_blocks[0](x)
        x = self._mixstyle(x)
        x = b.stages[1](x)                                 # 28 x 28
        if self.ms:
            x = self.ms_blocks[1](x)
        x = self._mixstyle(x)
        f3 = self._stage3_pruned(x) if self.prune else b.stages[2](x)      # 14 x 14
        return f3, b.stages[3](f3)                         # 7 x 7

    def set_crop_map(self, cls2crop):
        """crophead: class index -> crop index. The crop classifier reads the same fused vector as the class layer."""
        n = int(max(cls2crop)) + 1
        dev = self.crop_fc.weight.device
        self.crop_fc = nn.Linear(self.crop_fc.in_features, n).to(dev)
        nn.init.zeros_(self.crop_fc.weight); nn.init.zeros_(self.crop_fc.bias)
        self.register_buffer('cls2crop', torch.as_tensor(cls2crop, dtype=torch.long, device=dev), persistent=False)

    def _hierarchical(self, logits, z):
        """log P(class) = log P(crop of class) + log P(class | crop): softmax of the class logits within each crop,
        plus the log-softmax of the crop logits. Returned as logits (they are already normalized log-probabilities)."""
        L = logits.float()
        M = F.one_hot(self.cls2crop, self.crop_fc.out_features).T.bool()          # crops x classes
        lse = torch.stack([torch.logsumexp(L.masked_fill(~M[k], float('-inf')), 1) for k in range(M.shape[0])], 1)
        within = L - lse[:, self.cls2crop]
        cl = self.crop_fc(z.float())
        crop = F.log_softmax(cl, 1)[:, self.cls2crop]
        if self.hilead:
            self.hl = (cl, L, M) if self.crop_fc.training else None   # phase 1 too (head modules train)
            if self.hard and not self.training:   # hard routing: the predicted crop selects its disease head
                k = cl.argmax(1)
                return within.masked_fill(~M[k], -1e4).to(logits.dtype)
        return (within + crop).to(logits.dtype)

    def _pool14(self, f, s_leaf):
        """lesion14: inside the leaf (detached leaf weights), tokens that differ from the mean leaf token get more
        weight: a_i = w_i * softmax_i(tau * (1 - cos(f_i, mean leaf token)) + s_lesion_i). Healthy lamina dominates a
        plain leaf average when lesions are small; this pools towards the deviating (symptom) tokens."""
        if s_leaf is None:     # no leaf head (leaf='none'): every token counts, pooling acts on the backbone tokens
            w = torch.ones_like(f[:, :1], dtype=torch.float32)
        else:
            w = torch.sigmoid(s_leaf.float()).detach()                           # B x 1 x H x W
        ff = f.float()
        mean = (ff * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True).clamp_min(1e-6)
        if self.lespool == 'abmil':
            e = self.att_les(f.float()).float().flatten(1)
        elif self.lespool == 'cam':     # token logits through the same fusion and class layer as the pooled vector
            head = self.backbone.head
            t = self.proj3(self.norm3(ff.permute(0, 2, 3, 1)))                  # B x H x W x C
            e = head.fc(head.pre_logits(t)).float().amax(-1).flatten(1)
        else:
            dev = 1 - F.cosine_similarity(ff, mean, dim=1).unsqueeze(1)          # B x 1 x H x W
            e = (self.lesion14 * dev + self.scorer_les(f).float()).flatten(1)
        a = (w.flatten(1) * torch.softmax(e, 1)).view_as(w)
        return ((ff * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True).clamp_min(1e-8)).to(f.dtype)

    def _mixstyle(self, x, p=0.5, alpha=0.1):
        """MixStyle: with probability p the channel-wise mean and standard deviation of every image's feature map are
        mixed with those of another image of the batch (lambda ~ Beta(0.1, 0.1)). Early-layer statistics carry the
        imaging style (light, sharpness, sensor), so the later layers must not depend on it. Training only."""
        if not (self.mixstyle and self.training) or torch.rand(1).item() > p or x.shape[0] < 2:
            return x
        xf = x.float()
        mu = xf.mean((2, 3), keepdim=True)
        sig = (xf.var((2, 3), keepdim=True) + 1e-6).sqrt()
        if self.mixstyle == 'leaf' and self._mask is not None:   # statistics of the leaf pixels where a mask exists
            m = self._mask
            w = F.adaptive_avg_pool2d(m.clamp(0, 1), x.shape[-2:])
            ok = ((m.flatten(1).min(1).values >= 0) & (w.flatten(1).sum(1) > 4)).view(-1, 1, 1, 1)
            ws = w.sum((2, 3), keepdim=True).clamp_min(1e-6)
            mu_l = (xf * w).sum((2, 3), keepdim=True) / ws
            sig_l = ((((xf - mu_l) ** 2) * w).sum((2, 3), keepdim=True) / ws + 1e-6).sqrt()
            mu, sig = torch.where(ok, mu_l, mu), torch.where(ok, sig_l, sig)
        mu, sig = mu.detach(), sig.detach()
        lam = torch.distributions.Beta(alpha, alpha).sample((x.shape[0], 1, 1, 1)).to(x.device)
        perm = torch.randperm(x.shape[0], device=x.device)
        mu2, sig2 = lam * mu + (1 - lam) * mu[perm], lam * sig + (1 - lam) * sig[perm]
        return (((xf - mu) / sig) * sig2 + mu2).to(x.dtype)

    def _dann(self, f3, f4):
        """Adversarial alignment of the training datasets (after the multi-granularity alignment of Guo et al. 2025,
        here with training data only): two small discriminators guess the dataset of an image, one from every 14x14
        token and one from the pooled 7x7 feature. They see the features through a gradient-reversal layer, so the
        discriminators learn to tell the datasets apart while the backbone learns features on which they cannot."""
        rev = lambda t: t.detach() + (t.detach() - t)      # forward: t; backward: gradient times -1
        return self.dom_tok(rev(f3.float())), self.dom_img(rev(f4.float().mean((2, 3))))

    def _coc(self, f):
        """Channel-orthogonal constraint of Gui et al. 2021 (their Eq. 1): the largest cosine similarity between two
        channels of the final feature map, averaged over the batch. Pushes the channels to describe different things."""
        v = F.normalize(f.float().flatten(2), dim=2)                        # B x C x HW, unit length per channel
        sim = v @ v.transpose(1, 2)                                         # B x C x C cosine similarities
        eye = torch.eye(sim.shape[1], device=sim.device, dtype=torch.bool)
        return sim.masked_fill(eye, -1.0).flatten(1).max(1).values.mean()

    def _stage3_pruned(self, x):
        """Leaf-guided token pruning. The 14 x 14 stage holds 6 of the 12 blocks and over half of the computation.
        After `prune_after` blocks a scorer (supervised by the leaf masks, like the head's scorers) ranks the 196
        tokens; only the top `prune` share goes through the remaining blocks. The other tokens skip those blocks and
        are put back unchanged, so the next stage still gets a full 14 x 14 map. Attention runs on the kept tokens
        with their original relative-position biases; the block's 3 x 3 depthwise convolution runs on the full map
        (kept tokens updated, skipped tokens as they were) and is read at the kept positions.
        While only the head trains (phase 1) nothing is pruned, so the scorer learns before it is used."""
        st = self.backbone.stages[2]
        x = st.downsample(x).permute(0, 2, 3, 1)           # B x 14 x 14 x C
        for blk in st.blocks[:self.prune_after]:
            x = blk(x)
        B, H, W, C = x.shape
        N = H * W
        if self.prune_score == 'leaf':
            self.sp_score = self.scorer_p(x.permute(0, 3, 1, 2))            # B x 1 x 14 x 14 (also supervised)
            score = self.sp_score.flatten(1).float()
            head_only = self.scorer_p.training and not self.training        # phase 1: backbone frozen
        else:
            score, head_only = torch.rand(B, N, device=x.device), False     # control: random tokens
        if head_only:
            for blk in st.blocks[self.prune_after:]:
                x = blk(x)
            return x.permute(0, 3, 1, 2)
        K = max(1, int(round(N * self.prune)))
        idx = score.topk(K, dim=1).indices.sort(dim=1).values              # B x K kept positions
        gi = idx.unsqueeze(-1).expand(B, K, C)
        full = x.reshape(B, N, C)                           # every token; kept ones are refreshed block by block
        xk = full.gather(1, gi)
        for blk in st.blocks[self.prune_after:]:
            a = blk.attn
            bias = a.attention_biases[:, a.attention_bias_idxs]             # heads x N x N
            bias = bias[:, idx[:, :, None], idx[:, None, :]].permute(1, 0, 2, 3)   # B x heads x K x K
            y = a.norm(xk)
            q, k, v = a.qkv(y).view(B, K, a.num_heads, -1).split([a.key_dim, a.key_dim, a.val_dim], dim=3)
            y = F.scaled_dot_product_attention(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3),
                                               attn_mask=bias.to(q.dtype))
            xk = xk + blk.drop_path1(a.proj(y.transpose(1, 2).reshape(B, K, a.out_dim)))
            full = full.scatter(1, gi, xk.to(full.dtype))
            g = blk.local_conv(full.transpose(1, 2).reshape(B, C, H, W))
            xk = g.reshape(B, C, N).transpose(1, 2).gather(1, gi)
            xk = xk + blk.drop_path2(blk.mlp(xk))
            full = full.scatter(1, gi, xk.to(full.dtype))
        return full.reshape(B, H, W, C).permute(0, 3, 1, 2)

    def _pool(self, f, scorer):
        s = scorer(f) if scorer is not None else None
        if s is None or self.mode == 'aux':
            return f.mean((2, 3), keepdim=True), s
        w = torch.sigmoid(s.float())
        return ((f.float() * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True).clamp_min(1e-6)).to(f.dtype), s

    def _forward(self, x):
        f3, f4 = self._features(x)
        self.coc_loss = self._coc(f4) if self.coc and self.training else None
        self.dann_logits = self._dann(f3, f4) if self.dann >= 2 and self.dom_img.training else None
        # species logits are kept only while the head trains (read by the training loop); inference never computes them
        self.sp_logits = self.sp_head(f3.mean((2, 3)).float()) if self.species and self.sp_head.training else None
        p4, s4 = self._pool(f4, getattr(self, 'scorer', None))
        head = self.backbone.head
        if self.scales == 1:
            return head(p4), [s4]                          # head: pool (1x1, no-op) -> norm -> fc
        p3, s3 = self._pool(f3, getattr(self, 'scorer3', None))
        if self.lesion14:
            p3 = self._pool14(f3, s3)
        h = head.flatten(head.norm(head.global_pool(p4)))
        h3 = self.proj3(self.norm3(p3.flatten(1).float())).to(h.dtype)
        if self.fuse_drop and self.proj3.training:         # the classifier must also work without the 14x14 branch
            keep = (torch.rand(h3.shape[0], 1, device=h3.device) >= self.fuse_drop).to(h3.dtype)
            h3 = h3 * keep
        h = h + h3
        z = head.drop(head.pre_logits(h))
        logits = head.fc(z)
        if self.crophead:
            logits = self._hierarchical(logits, z)
        return logits, [s3, s4]

    def forward(self, x):
        """x: B x 3 x H x W -> logits.  Training input B x 4 x H x W (RGB + leaf mask in [0, 1], or -1 everywhere when
        the image has no mask) -> (logits, per-image scorer loss, per-image 'has a mask' flag)."""
        if x.shape[1] == 3:
            return self._forward(x)[0]
        m = x[:, 3:].float()
        self._mask = m
        try:
            logits, ss = self._forward(x[:, :3])
        finally:
            self._mask = None
        valid = (m.flatten(1).min(1).values >= 0).float()
        ss = [s for s in ss if s is not None] if self.mode in ('pool', 'aux') else []
        if self.sp_score is not None:
            ss = ss + [self.sp_score]                      # the pruning scorer learns from the same masks
        if not ss:
            return logits, torch.zeros_like(valid), torch.zeros_like(valid)
        bce = 0.0
        for s in ss:                                       # mean over the scales
            target = F.adaptive_avg_pool2d(m.clamp(0, 1), s.shape[-2:])     # share of each patch that is leaf
            bce = bce + F.binary_cross_entropy_with_logits(s.float(), target, reduction='none').mean((1, 2, 3)) / len(ss)
        return logits, bce * valid, valid

    @torch.no_grad()
    def leaf_map(self, x, size=None):
        """Explanation: the token weights in [0, 1] at the finest scale the head has (14x14 with scales=2, else 7x7),
        optionally upsampled to `size`."""
        w = torch.sigmoid(self._forward(x[:, :3])[1][0].float())
        return F.interpolate(w, size=size, mode='bilinear', align_corners=False) if size else w


def wrap(backbone, mode, scales=1, ms=False, species=0, **prune):
    return LeafHeadNet(backbone, mode, scales, ms, species, **prune)


def wrap_recipe(backbone, recipe, n_species=0, n_domains=0):
    """recipe keys: leaf (pool|aux|attn), leaf_scales (1|2), ms (1 = multi-scale lesion blocks),
    species (1 = auxiliary crop-species head; n_species = number of crops, set by the caller),
    prune (share of 14x14 tokens kept), prune_after (blocks before pruning, default 1), prune_score (leaf | rand),
    fuse_drop (chance the 14x14 head branch is off), coc (channel-orthogonal loss), mixstyle, cropmix (wrapper only:
    the training loop mixes leaves of one crop and needs the 4-channel input)."""
    if not any(recipe.get(k) for k in ('leaf', 'ms', 'species', 'prune', 'coc', 'mixstyle', 'cropmix', 'dann', 'lesion14', 'crophead')):
        return backbone
    return LeafHeadNet(backbone, recipe.get('leaf') or 'none', recipe.get('leaf_scales', 1), recipe.get('ms'),
                       n_species if recipe.get('species') else 0, prune=recipe.get('prune'),
                       prune_after=recipe.get('prune_after', 1), prune_score=recipe.get('prune_score', 'leaf'),
                       fuse_drop=recipe.get('fuse_drop', 0.0), coc=recipe.get('coc'), mixstyle=recipe.get('mixstyle'),
                       dann=n_domains if recipe.get('dann') else 0, lesion14=recipe.get('lesion14', 0.0),
                       crophead=recipe.get('crophead'), lespool=recipe.get('lespool', 'dev'))



# ---------------------------------------------------------------------------------------------------------------------
# The final model of the paper (LeafHybrid-11M-B-LESCROP, 10.81M parameters, Fig. "Architecture of LeafHybrid").
# Every component of the architecture diagram is switched on here; none of them is optional in the final model:
#   ms=True            lesion blocks 1 and 2 after the 56x56 and 28x28 stages          (diagram: Lesion block 1/2, panel a)
#   mixstyle=True      MixStyle on the output of both lesion blocks, training only      (diagram: MixStyle on output)
#   mode='pool'        7x7 leaf scorer + leaf-weighted pooling                          (diagram: 7x7 leaf scorer)
#   scales=2           14x14 leaf scorer + fusion z = LN(h7) + U LN(h14)                (diagram: 14x14 leaf scorer, +)
#   lesion14=5.0       lesion-focused pooling of the 14x14 tokens, tau = 5, lespool 'dev' (diagram: panel b)
#   fuse_drop=0.3      branch dropout: 14x14 branch off for 30% of images, training only (diagram: branch dropout 30%)
#   crophead=True      log P(class) = log P(crop) + log P(class | crop)                 (diagram: panel c)
#   leaf-mask loss     returned by forward() for 4-channel (RGB + mask) training input; the training loop adds
#                      FINAL_LEAF_LAMBDA * loss (vit_baselines.py)                       (diagram: leaf-mask loss, lambda 0.5)
# Branch dropout, MixStyle and the leaf-mask loss act in training only, by design; at test time the model takes RGB only.
FINAL_RECIPE = {'leaf': 'pool', 'leaf_scales': 2, 'ms': 1, 'fuse_drop': 0.3, 'mixstyle': 1, 'lesion14': 5.0,
                'crophead': 1}
FINAL_LEAF_LAMBDA = 0.5


def build_final(backbone, classes):
    """The final LeafHybrid on a TinyViT-11M backbone (timm 'tiny_vit_11m_224.dist_in22k_ft_in1k', drop_path_rate=0,
    num_classes=len(classes)). classes: names 'Crop__disease'. Identical to wrap_recipe(backbone, FINAL_RECIPE) +
    set_crop_map, as used for every run of the final model."""
    m = LeafHeadNet(backbone, mode='pool', scales=2, ms=True, fuse_drop=0.3, mixstyle=True, lesion14=5.0,
                    crophead=True, lespool='dev')
    crops = sorted({c.split('__')[0] for c in classes})
    m.set_crop_map([crops.index(c.split('__')[0]) for c in classes])
    assert m.ms and m.mixstyle and m.mode == 'pool' and m.scales == 2 and m.lesion14 == 5.0 and m.fuse_drop == 0.3 \
        and m.crophead and m.lespool == 'dev', 'final model: every component of the architecture must be on'
    return m

class JointTF:
    """Training transform for (image, mask): the same random crop and flips on both, photometric augmentation on the
    image only. Returns a 4-channel tensor: normalized RGB + mask in [0, 1] (-1 everywhere when mask is None)."""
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
            m = TF.resized_crop(m, i, j, h, w, [self.size, self.size], antialias=True)
            if hf: m = TF.hflip(m)
            if vf: m = TF.vflip(m)
            mt = TF.to_tensor(m)
        return torch.cat([x, mt], 0)


def _selftest():
    import timm
    from torch.utils.flop_counter import FlopCounterMode
    torch.manual_seed(0)

    def gmacs(m, x):
        with FlopCounterMode(display=False) as fc:
            m(x)
        return fc.get_total_flops() / 2e9

    for name in ['tiny_vit_5m_224', 'tiny_vit_11m_224']:
        base = timm.create_model(name, pretrained=False, num_classes=18, drop_path_rate=0.0).eval()
        x = torch.randn(2, 3, 224, 224)
        n0, g0 = sum(p.numel() for p in base.parameters()), gmacs(base, x[:1])
        for mode, scales, ms, sp in [('pool', 1, False, 0), ('aux', 1, False, 0), ('attn', 1, False, 0), ('pool', 2, False, 0),
                                     ('none', 1, True, 0), ('pool', 2, True, 0), ('attn', 2, True, 0),
                                     ('none', 1, False, 3), ('pool', 2, True, 3)]:
            ref = base(x)                 # again per config: the train-mode pass below moves the BatchNorm statistics
            net = wrap(base, mode, scales, ms, sp).eval()
            out = net(x)
            assert net.sp_logits is None                       # inference never computes the species logits
            assert torch.allclose(out, ref, atol=1e-4), (name, mode, scales, ms, (out - ref).abs().max())   # zero-init
            mask = torch.zeros(2, 1, 224, 224); mask[0, :, :112] = 1; mask[1] = -1            # image 2 has no mask
            net.train()
            logits, aux, valid = net(torch.cat([x, mask], 1))
            sup = mode in ('pool', 'aux')
            assert logits.shape == (2, 18) and valid.tolist() == ([1.0, 0.0] if sup else [0.0, 0.0])
            assert aux[1] == 0 and (not sup or abs(aux[0].item() - 0.6931) < 1e-3)            # BCE at logit 0 = ln 2
            assert (net.sp_logits is not None and net.sp_logits.shape == (2, 3)) if sp else net.sp_logits is None
            (logits.sum() + aux.sum() + (net.sp_logits.sum() if sp else 0)).backward()
            assert not sp or net.sp_head.weight.grad.abs().sum() > 0
            new = [p for n, p in net.named_parameters() if not n.startswith('backbone.')]
            # zero-initialized output layers get a gradient at once (layers behind them only after the first step)
            for n in ['scorer', 'scorer3']:
                # (unsupervised scorer3 sits behind the zero-initialized proj3: its gradient starts after step 1)
                if mode != 'none' and hasattr(net, n) and not (n == 'scorer3' and mode == 'attn'):
                    assert getattr(net, n)[-1].weight.grad.abs().sum() > 0, (name, mode, n)
            if scales == 2:
                assert net.proj3.weight.grad.abs().sum() > 0
            if ms:
                assert all(b.fuse.weight.grad.abs().sum() > 0 for b in net.ms_blocks)
            net.zero_grad(); net.eval()
            if mode != 'none':
                assert net.leaf_map(x, size=(224, 224)).shape == (2, 1, 224, 224)
                assert net.leaf_map(x).shape[-1] == (14 if scales == 2 else 7)
            n1 = sum(p.numel() for p in net.parameters())
            print(f'{name} leaf={mode} scales={scales} ms={int(ms)} species={sp}: {n0 / 1e6:.2f}M -> {n1 / 1e6:.3f}M params '
                  f'(+{(n1 - n0) / 1e3:.0f}k), {g0:.3f} -> {gmacs(net, x[:1]):.3f} GMACs, '
                  f'{len(net.get_classifier())} head modules, {len(net.fast_modules())} fast modules; start == backbone')
    from PIL import Image
    import torchvision.transforms as T
    im = Image.new('RGB', (300, 200), (10, 120, 30)); mk = Image.new('L', (300, 200), 0); mk.paste(255, (0, 0, 150, 200))
    t = JointTF(224, (0.35, 1.0), T.ToTensor())(im, mk)
    assert t.shape == (4, 224, 224) and 0 <= t[3].min() and t[3].max() <= 1
    assert JointTF(224, (0.35, 1.0), T.ToTensor())(im)[3].eq(-1).all()
    print('self-test passed')


if __name__ == '__main__':
    _selftest()

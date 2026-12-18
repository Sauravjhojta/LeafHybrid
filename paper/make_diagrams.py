"""Architecture and methodology diagrams drawn at print size (IEEE double column, 7.16 in) so that every label is >= 7 pt.
Usage (vitenv): python make_diagrams.py  ->  figures/fig_architecture.pdf/.png, figures/fig_method.pdf/.png"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG = Path(__file__).resolve().parent / 'figures'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42})
C = dict(conv='#CFE0F5', conv_e='#4A7AB8', attn='#FCE8B2', attn_e='#C99A1E', les='#D3EDCB', les_e='#4E9A3E', head='#F7D2CF', head_e='#B3261E',
         out='#E6E6E6', out_e='#6E6E6E', ink='#1F1F1F', band1='#EEF4FB', band2='#FFF6E6', band3='#F3EEF9', b1e='#4A7AB8', b2e='#C99A1E', b3e='#6A4CA0')


def box(ax, x, y, w, h, text, fc, ec, fs=7, bold=False, dashed=False, r=0.04, color=None, ha='center', lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw,
                                ls='--' if dashed else '-'))
    tx = x + w / 2 if ha == 'center' else x + 0.06
    ax.text(tx, y + h / 2, text, ha=ha, va='center', fontsize=fs, fontweight='bold' if bold else 'normal', color=color or C['ink'],
            linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color='#333333', lw=0.9, ls='-', conn='arc3'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, lw=lw, color=color, ls=ls,
                                 connectionstyle=conn, shrinkA=0, shrinkB=0))


def architecture():
    W, H = 7.16, 4.68
    LES_L, HEAD_L, KEY = '#EAF5E6', '#FCEBEA', 2.2     # lighter fills: proposed parts without an established cross-dataset gain
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    # ---------------- backbone row
    y, h = 3.62, 0.80
    blocks = [(0.08, 0.62, 'Leaf\nphoto\n224×224', C['out'], C['out_e']),
              (0.82, 0.78, 'Conv stem +\nMBConv\n56×56×64', C['conv'], C['conv_e']),
              (1.72, 0.62, 'Lesion\nblock 1 *', LES_L, C['les_e']),
              (2.46, 0.80, 'Attention\nstage 1 (×2)\n28×28×128', C['attn'], C['attn_e']),
              (3.38, 0.62, 'Lesion\nblock 2 *', LES_L, C['les_e']),
              (4.12, 0.80, 'Attention\nstage 2 (×6)\n14×14×256', C['attn'], C['attn_e']),
              (5.04, 0.80, 'Attention\nstage 3 (×2)\n7×7×448', C['attn'], C['attn_e'])]
    for x, w, t, fc, ec in blocks:
        box(ax, x, y, w, h, t, fc, ec, fs=7)
    for (x0, w0, *_), (x1, *_r) in zip(blocks[:-1], blocks[1:]):
        arrow(ax, x0 + w0, y + h / 2, x1, y + h / 2)
    for x in (1.72, 3.38):
        box(ax, x - 0.09, 3.20, 0.74, 0.26, 'MixStyle on\noutput (training)', 'white', '#888888', fs=5.8, dashed=True)
        arrow(ax, x + 0.31, 3.46, x + 0.31, 3.62, color='#888888', ls='--')
    # ---------------- head row
    yh, hh = 2.38, 0.62
    box(ax, 3.28, yh, 0.78, hh, '14×14 leaf\nscorer *\n(weights $w_i$)', HEAD_L, C['head_e'], fs=6.4)
    box(ax, 4.16, yh, 0.90, hh, '★ Lesion-\nfocused\npooling (b)', C['head'], C['head_e'], fs=6.6, bold=True, lw=KEY)
    box(ax, 5.14, yh, 0.84, hh, '7×7 leaf scorer *\n+ leaf-weighted\npooling', HEAD_L, C['head_e'], fs=6.3)
    arrow(ax, 4.30, y, 3.80, yh + hh)
    arrow(ax, 4.62, y, 4.62, yh + hh)
    arrow(ax, 4.06, yh + hh / 2, 4.16, yh + hh / 2)
    arrow(ax, 5.44, y, 5.44, yh + hh)
    box(ax, 6.06, 3.72, 0.32, 0.60, '+', 'white', '#333333', fs=10)
    ax.text(6.22, 4.50, r'$z=\mathrm{LN}(h_7)+U\,\mathrm{LN}(h_{14})$', ha='center', fontsize=6.3, color='#333333')
    arrow(ax, 4.95, yh + hh, 6.10, 3.72, conn='arc3,rad=-0.25')
    arrow(ax, 5.75, yh + hh, 6.18, 3.72, conn='arc3,rad=-0.1')
    ax.text(4.61, yh - 0.12, 'branch dropout 30% (training)', ha='center', fontsize=6.3, color='#666666', style='italic')
    box(ax, 6.46, 3.62, 0.64, 0.80, '★ Crop →\ndisease\nhead (c)', C['head'], C['head_e'], fs=6.6, bold=True, lw=KEY)
    arrow(ax, 6.38, 4.02, 6.46, 4.02)
    box(ax, 6.46, 3.06, 0.64, 0.38, 'P(class)', C['out'], C['out_e'], fs=7, bold=True)
    arrow(ax, 6.78, 3.62, 6.78, 3.44)
    box(ax, 6.06, 2.38, 1.04, 0.52, 'Leaf-mask loss on\nboth leaf scorers\n(λ = 0.5), training only', 'white', '#888888', fs=6.3, dashed=True)
    arrow(ax, 6.06, 2.64, 5.96, 2.64, color='#888888', ls='--')
    # legend + cost (left of the head row)
    leg = [(C['conv'], C['conv_e'], 'pretrained convolution', False, 0.8), (C['attn'], C['attn_e'], 'pretrained attention', False, 0.8),
           (C['head'], C['head_e'], '★ key component (gain in 9 of 9 cross-dataset splits)', False, KEY),
           (LES_L, C['les_e'], '* proposed, light fill: no established cross-dataset gain', False, 0.8), ('white', '#888888', 'training only', True, 0.8)]
    for k, (fc, ec, t, d, lw_) in enumerate(leg):
        x, yy = 0.12, 2.98 - k * 0.19
        ax.add_patch(FancyBboxPatch((x, yy - 0.06), 0.16, 0.12, boxstyle='round,pad=0,rounding_size=0.02', fc=fc, ec=ec, lw=lw_, ls='--' if d else '-'))
        ax.text(x + 0.22, yy, t, fontsize=6.4, va='center')

    # ---------------- detail panels
    py, ph = 0.10, 1.82
    ax.add_patch(FancyBboxPatch((0.08, py), 2.16, ph, boxstyle='round,pad=0,rounding_size=0.05', fc='#F2FAEF', ec=C['les_e'], lw=0.9))
    ax.text(0.16, py + ph - 0.14, '(a) Lesion block * (first version)', fontsize=7.3, fontweight='bold', color=C['les_e'], va='center')
    box(ax, 0.16, 0.86, 0.42, 0.44, 'Group\nNorm', 'white', C['les_e'], fs=6.5)
    for k, t in enumerate(['Conv 1×1', 'DW 3×3 → 1×1', 'DW 5×5 → 1×1', 'AvgPool 3×3 → 1×1']):
        yy = 1.40 - k * 0.30
        box(ax, 0.625, yy, 0.80, 0.23, t, 'white', C['les_e'], fs=5.2)
        arrow(ax, 0.58, 1.08, 0.625, yy + 0.115)
        arrow(ax, 1.425, yy + 0.115, 1.45, 1.08)
    box(ax, 1.45, 0.78, 0.50, 0.60, 'concat,\nGELU,\nconv 1×1\n(zero init)', 'white', C['les_e'], fs=5.9)
    box(ax, 1.98, 0.93, 0.20, 0.30, '+', 'white', '#333333', fs=9)
    arrow(ax, 1.94, 1.08, 1.98, 1.08)
    ax.text(1.16, py + 0.17, 'residual block, starts as identity;\nGroupNorm: no running statistics', ha='center', fontsize=6.1, style='italic', color='#444444', va='center')
    ax.add_patch(FancyBboxPatch((2.32, py), 2.56, ph, boxstyle='round,pad=0,rounding_size=0.05', fc='#FDF1F0', ec=C['head_e'], lw=0.9))
    ax.text(2.40, py + ph - 0.14, '(b) ★ Lesion-focused pooling', fontsize=7.3, fontweight='bold', color=C['head_e'], va='center')
    lines = [('leaf weight (detached)', r'$w_i=\mathrm{sigmoid}(g(f_i))$'), ('mean leaf token', r'$\bar f=\sum_i w_i f_i\,/\sum_i w_i$'),
             ('deviation', r'$d_i=1-\cos(f_i,\bar f)$'), ('pooling weight', r'$a_i=w_i\,\mathrm{softmax}_i(\tau d_i+r_i)$'),
             ('pooled vector', r'$h_{14}=\sum_i a_i f_i\,/\sum_i a_i$')]
    for k, (a_, b_) in enumerate(lines):
        yy = py + ph - 0.42 - k * 0.235
        ax.text(2.42, yy, a_, fontsize=6.6, va='center', color='#333333')
        ax.text(3.52, yy, b_, fontsize=7, va='center')
    ax.text(3.60, py + 0.17, 'tokens unlike the leaf mean (symptoms) gain weight;\n' + r'$\tau=5$ fixed, $r_i$ learned; no lesion labels needed', ha='center', fontsize=6.1, style='italic', color='#444444', va='center')
    ax.add_patch(FancyBboxPatch((4.96, py), 2.14, ph, boxstyle='round,pad=0,rounding_size=0.05', fc='#FDF1F0', ec=C['head_e'], lw=0.9))
    ax.text(5.04, py + ph - 0.14, '(c) ★ Crop → disease head', fontsize=7.3, fontweight='bold', color=C['head_e'], va='center')
    box(ax, 5.04, 0.88, 0.48, 0.44, 'fused\nfeature z', 'white', '#666666', fs=6.4)
    box(ax, 5.60, 1.22, 0.92, 0.34, 'class logits:\nsoftmax in crop', 'white', C['head_e'], fs=6.1)
    box(ax, 5.60, 0.66, 0.92, 0.34, 'crop logits (3):\nlog-softmax', 'white', C['head_e'], fs=6.1)
    arrow(ax, 5.52, 1.10, 5.60, 1.39); arrow(ax, 5.52, 1.10, 5.60, 0.83)
    box(ax, 6.58, 0.90, 0.44, 0.40, 'sum of\nlog-prob.', 'white', C['head_e'], fs=6.1)
    arrow(ax, 6.52, 1.39, 6.58, 1.16); arrow(ax, 6.52, 0.83, 6.58, 1.04)
    ax.text(6.03, py + 0.17, r'$\log P(c)=\log P(\mathrm{crop}\,c)+\log P(c\,|\,\mathrm{crop})$', ha='center', fontsize=6.6, va='center')
    fig.savefig(FIG / 'fig_architecture.pdf'); fig.savefig(FIG / 'fig_architecture.png', dpi=300); plt.close(fig)


def methodology():
    W, H = 7.16, 3.75
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    bands = [(2.62, 1.05, C['band1'], C['b1e'], 'DATA AND TRAINING'), (1.42, 1.05, C['band2'], C['b2e'], 'MODEL AND PROTOCOL'),
             (0.08, 1.20, C['band3'], C['b3e'], 'EVALUATION')]
    for y, h, fc, ec, t in bands:
        ax.add_patch(FancyBboxPatch((0.05, y), W - 0.10, h, boxstyle='round,pad=0,rounding_size=0.06', fc=fc, ec='none'))
        ax.text(0.14, y + h - 0.12, t, fontsize=7.5, fontweight='bold', color=ec, va='center')
    def step(x, y, w, h, n, title, body, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.05', fc='white', ec=ec, lw=1.0))
        ax.add_patch(plt.Circle((x + 0.15, y + h - 0.16), 0.10, color=ec))
        ax.text(x + 0.15, y + h - 0.16, str(n), color='white', fontsize=7, ha='center', va='center', fontweight='bold')
        ax.text(x + 0.31, y + h - 0.16, title, fontsize=7.5, fontweight='bold', va='center')
        ax.text(x + 0.10, y + h - 0.34, body, fontsize=6.8, va='top', linespacing=1.3)
    bw, bh = 2.22, 0.80
    xs = [0.14, 2.47, 4.80]
    step(xs[0], 2.68, bw, bh, 1, 'Three public datasets', 'PlantVillage (lab), PlantCity, PlantDoc\n(field); tomato, corn, apple; 29,939\nphotos, 25 classes, duplicates removed', C['b1e'])
    step(xs[1], 2.68, bw, bh, 2, 'Leaf masks (training only)', 'lab: background color rule\nfield: depth + SAM candidates, learned\nselector (a U-Net gives similar masks)', C['b1e'])
    step(xs[2], 2.68, bw, bh, 3, 'Training recipe', 'class-equalized background swap of lab\nand field photos; strong augmentation;\nfixes: frozen BatchNorm, no stoch. depth', C['b1e'])
    step(xs[2], 1.48, bw, bh, 4, 'LeafHybrid (10.8M)', 'pretrained TinyViT-11M + lesion blocks,\nleaf-aware head, lesion-focused pooling,\ncrop → disease head', '#B3261E')
    step(xs[1], 1.48, bw, bh, 5, 'Two-phase fine-tuning', 'phase 1: head only, 3 epochs\nphase 2: all layers, ≤ 30 epochs,\nearly stopping on source validation loss', C['b2e'])
    step(xs[0], 1.48, bw, bh, 6, '30 runs per model', '12 splits: 3 in-domain (1 seed), 3 leave-one-\ndataset-out + 6 transfers (3 seeds); split-\nlevel tests, Bonferroni (≈120), nested rule', C['b2e'])
    for a, b in [(xs[0] + bw, xs[1]), (xs[1] + bw, xs[2])]:
        arrow(ax, a + 0.02, 3.08, b - 0.02, 3.08, lw=1.1)
    arrow(ax, xs[2] + bw / 2, 2.68, xs[2] + bw / 2, 2.28, lw=1.1)
    for a, b in [(xs[2], xs[1] + bw), (xs[1], xs[0] + bw)]:
        arrow(ax, a - 0.02, 1.88, b + 0.02, 1.88, lw=1.1)
    arrow(ax, xs[0] + bw / 2, 1.48, xs[0] + bw / 2, 1.16, lw=1.1)
    ev = [('Accuracy', '15 baselines, 86M\nmodels with the\nsame recipe'), ('Ablations', 'components, per-crop\nheads, pooling\nbaselines, sensitivity'),
          ('Explanations', 'painted lesions,\ndeletion / insertion,\nstability'), ('Reliability', 'calibration,\n9 corruptions ×\n3 strengths'),
          ('External', 'Field-PV, untouched\nPlantWild, re-run\nwith new seeds'), ('Deployment', '8-bit weights,\nAndroid phone\nlatency')]
    ew, gap = 1.10, 0.068
    for k, (t, b) in enumerate(ev):
        x = 0.14 + k * (ew + gap)
        ax.add_patch(FancyBboxPatch((x, 0.16), ew, 0.84, boxstyle='round,pad=0,rounding_size=0.05', fc='white', ec=C['b3e'], lw=1.0))
        ax.text(x + ew / 2, 0.85, t, ha='center', va='center', fontsize=7.5, fontweight='bold', color=C['b3e'])
        ax.text(x + ew / 2, 0.47, b, ha='center', va='center', fontsize=6.7, linespacing=1.3)
    fig.savefig(FIG / 'fig_method.pdf'); fig.savefig(FIG / 'fig_method.png', dpi=300); plt.close(fig)


if __name__ == '__main__':
    architecture(); methodology(); print('written', FIG / 'fig_architecture.pdf', FIG / 'fig_method.pdf')

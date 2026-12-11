'''fig 4: impact of dexel (dead-pixel) correction on noise reduction with an advanced algorithm.

a) synthetic raw image: many circles of different sizes and intensities, with poisson and read noise.
b) the same image after simulating dead dexels: random pixels set to 0.
c) dead-pixel correction: each dead pixel replaced by the median of its non-dead 3 x 3 neighbours.
d) denoised raw image (non-local means on a).
e) denoised corrected image (the same non-local means on c).
f) |e - d|

output: one png, <out>/fig4_dead_pixel_correction.png

simulation (all random draws seeded):
    scene        background BACKGROUND_E + N_CIRCLES discs, radius RADIUS_PX, peak height HEIGHT_E above
                 background (electrons), random positions; discs add where they overlap
    raw (a)      OFFSET_ADU + poisson(scene) + normal(0, READ_NOISE_E), gain 1 adu per electron
    dead (b)     DEAD_FRACTION of the pixels, chosen at random, set to 0 adu
    corrected (c) dead pixel = median of its non-dead 3 x 3 neighbours (the bad-pixel map is known exactly)
    denoising    skimage.restoration.denoise_nl_means, PATCH x PATCH patches, search distance SEARCH_PX,
                 h = NLM_H * the noise s.d. estimated from the raw image (median absolute difference of
                 neighbouring pixels); the same settings for d and e
'''
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import denoise_nl_means

# Simulation parameters
N_PX = 256                  # image size, n x n pixels
N_CIRCLES = 60              # number of discs
RADIUS_PX = (3, 25)         # disc radius range
HEIGHT_E = (50, 600)        # disc intensity range above background (electrons)
BACKGROUND_E = 50           # uniform background (electrons)
OFFSET_ADU = 100.0          # camera offset
READ_NOISE_E = 2.0          # read noise s.d. (electrons = adu here)
DEAD_FRACTION = 0.10        # fraction of dead dexels
PATCH = 5                   # non-local means patch size
SEARCH_PX = 6               # non-local means search distance
NLM_H = 0.8                 # filter strength, in units of the estimated noise s.d.
SEED = 4


FIG_W_IN, FIG_H_IN = 12.0, 6.8
FONT_PT = 11
DISPLAY_PERCENTILES = (0.5, 99.5)   
IMG_CMAP = plt.get_cmap('magma').copy()
IMG_CMAP.set_under('black')
DIFF_CMAP = 'pink'


def make_scene(rng):
    '''noise-free scene in electrons: background plus discs of random size and intensity.'''
    y, x = np.mgrid[:N_PX, :N_PX]
    scene = np.full((N_PX, N_PX), float(BACKGROUND_E))
    for _ in range(N_CIRCLES):
        r = rng.uniform(*RADIUS_PX)
        cy, cx = rng.uniform(0, N_PX, 2)
        scene[(y - cy) ** 2 + (x - cx) ** 2 <= r ** 2] += rng.uniform(*HEIGHT_E)
    return scene


def estimate_sigma(img):
    '''robust noise s.d.: median absolute difference of horizontal neighbours (edges are outliers and ignored).'''
    d = np.diff(img, axis=1)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)


def correct_dead(img, dead):
    '''replace each dead pixel by the median of its non-dead 3 x 3 neighbours (nan if all are dead).'''
    padded = np.pad(np.where(dead, np.nan, img), 1, mode='reflect')
    shifts = [padded[1 + dy:1 + dy + N_PX, 1 + dx:1 + dx + N_PX]
              for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    med = np.nanmedian(np.stack(shifts), axis=0)
    out = img.copy()
    out[dead] = med[dead]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-o', '--out', type=Path, default=Path('fig4_out'), help='output folder')
    p.add_argument('--dead-fraction', type=float, default=DEAD_FRACTION)
    p.add_argument('--dpi', type=int, default=600)
    p.add_argument('--show', action='store_true', help='open the figure in a window')
    args = p.parse_args()

    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': FONT_PT, 'axes.titlesize': FONT_PT + 1,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',     # keep text editable and as vector
    })

    rng = np.random.default_rng(SEED)
    scene = make_scene(rng)
    raw = OFFSET_ADU + rng.poisson(scene) + rng.normal(0, READ_NOISE_E, scene.shape)       # a
    dead = rng.random(scene.shape) < args.dead_fraction
    with_dead = np.where(dead, 0.0, raw)                                                   # b
    corrected = correct_dead(with_dead, dead)                                              # c
    n_unfixable = int(np.isnan(corrected).sum())
    if n_unfixable:
        raise SystemExit(f'{n_unfixable} dead pixels have no live neighbour; lower --dead-fraction')

    sigma = float(estimate_sigma(raw))
    nlm = dict(patch_size=PATCH, patch_distance=SEARCH_PX, h=NLM_H * sigma, sigma=sigma, fast_mode=True)
    den_raw = denoise_nl_means(raw, **nlm)                                                 # d
    den_corr = denoise_nl_means(corrected, **nlm)                                          # e
    diff = np.abs(den_corr - den_raw)                                                      # f

    # where does the error end up?
    near = ndi.binary_dilation(dead, np.ones((PATCH, PATCH), bool))   # within half a patch of a dead pixel
    interp_err = np.abs(corrected - raw)[dead]
    print(f'dead pixels: {dead.sum()} ({dead.mean() * 100:.1f} %), noise s.d. estimate {sigma:.1f} adu')
    print(f'correction error at dead pixels (|c - a|): mean {interp_err.mean():.1f} adu, max {interp_err.max():.0f} adu')
    print(f'|e - d| > 0.5 adu: {(diff > 0.5).sum()} px = {(diff > 0.5).sum() / dead.sum():.1f} x the number of dead pixels')
    print(f'share of total |e - d| on the dead pixels themselves {diff[dead].sum() / diff.sum() * 100:.0f} %, '
          f'within {PATCH // 2} px of one {diff[near].sum() / diff.sum() * 100:.0f} %, '
          f'further away {diff[~near].sum() / diff.sum() * 100:.0f} %')

    fig, axes = plt.subplots(2, 3, figsize=(FIG_W_IN, FIG_H_IN), constrained_layout=True)
    # bottom of the scale at the raw minimum, so only dead pixels (0 adu) fall below it and show as black
    lo, hi = raw.min(), np.percentile(raw, DISPLAY_PERCENTILES[1])
    d_hi = np.percentile(diff, 99.9)
    panels = [
        ('A', raw, 'Synthetic raw image', IMG_CMAP, lo, hi, 'Intensity (ADU)'),
        ('B', with_dead, f'Dead Pixel ({dead.mean() * 100:.0f} %)', IMG_CMAP, lo, hi, 'Intensity (ADU)'),
        ('C', corrected, 'Dead-pixel corrected\n(3 × 3 median)', IMG_CMAP, lo, hi, 'Intensity (ADU)'),
        ('D', den_raw, 'Denoised raw', IMG_CMAP, lo, hi, 'Intensity (ADU)'),
        ('E', den_corr, 'Denoised corrected', IMG_CMAP, lo, hi, 'Intensity (ADU)'),
        ('F', diff, 'Absolute difference\nof E & D', DIFF_CMAP, 0, d_hi, 'ADU (square-root scale)'),
    ]
    for ax, (letter, img, title, cmap, vmin, vmax, label) in zip(axes.flat, panels):
        if letter == 'F':   # square-root scale, so the faint spread around each dead pixel is visible
            im = ax.imshow(img, cmap=cmap, norm=mpl.colors.PowerNorm(0.5, vmin=vmin, vmax=vmax),
                           interpolation='nearest')
        else:
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label=label)
        ax.text(-0.08, 1.02, letter, transform=ax.transAxes, fontsize=FONT_PT + 4, fontweight='bold',
                va='bottom', ha='right')

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    png = out / 'fig4_dead_pixel_correction.png'
    fig.savefig(png, dpi=args.dpi)
    print(f'saved {png.resolve()}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()

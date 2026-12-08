#!/usr/bin/env python
'''fig 8: stitching overlapping tiles changes the noise statistics in the seams.

same style as fig 2 and fig 7 (183 mm wide, 7 pt sans-serif, lowercase bold panel letters, viridis accents).
needs numpy, matplotlib and tifffile.

usage:
    python fig8_stitching_quarep.py -o fig8_out
    python fig8_stitching_quarep.py -o fig8_out --frames 200          # quick preview of panel d
    python fig8_stitching_quarep.py -o fig8_out --fusion linear       # linear blending instead of averaging

simulation (all random draws seeded, every parameter is written to fig8_provenance.json):
    scene      chessboard of SQUARE_PX squares at LOW_E and HIGH_E electrons
    tiles      N_TILES x N_TILES tiles of TILE_PX dexels that overlap their neighbours by OVERLAP, acquired in a
               snake by rows. each tile is its own exposure: offset + read noise + poisson(scene), in adu (camera
               gain 1 adu per electron), so the noise of two tiles is independent where they overlap
    stitching  tiles placed at their known positions (no registration error) and fused as in the grid/collection
               stitching of preibisch et al. (bioinformatics 2009, doi 10.1093/bioinformatics/btp184):
               'average'  mean of the tiles that cover a dexel
               'linear'   linear blending, each tile weighted by a ramp that falls to zero at its edge

panels:
    a  one raw tile
    b  the tiles as acquired, drawn apart, with arrows in acquisition order
    c  the stitched image of the same acquisition
    d  per-dexel variance of the stitched image over N_FRAMES repeated acquisitions, divided by the poisson +
       read-noise model for that dexel's mean, var = (mean - offset) + read_noise^2. a weighted mean of k
       independent tiles with weights w has variance sum(w^2) / sum(w)^2 times the model: 1/2 where two tiles are
       averaged and 1/4 where four are
'''
import argparse
import json
import platform
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import tifffile

# ---- simulation settings ----------------------------------------------------------------------------
TILE_PX = 256                   # tile size, n x n dexels
N_TILES = 4                     # tiles per row and per column
OVERLAP = 0.16                  # fraction of a tile shared with each neighbour
SQUARE_PX = 32                  # side of a chessboard square
LOW_E = 100                     # signal of the dark squares (electrons)
HIGH_E = 500                    # signal of the bright squares (electrons)
OFFSET_ADU = 100.0              # camera offset (bias)
READ_NOISE_E = 1.0              # read noise, s.d. in electrons (= adu here)
N_FRAMES = 2_000                # repeated acquisitions of the whole mosaic in panel d
SEED = 10

OVERLAP_PX = round(OVERLAP * TILE_PX)
STEP_PX = TILE_PX - OVERLAP_PX                          # distance between neighbouring tiles
MOSAIC_PX = TILE_PX + (N_TILES - 1) * STEP_PX

# ---- figure settings (match fig 2 and fig 7) --------------------------------------------------------
FIG_W_MM = 183
FIG_H_MM = 58
IMAGE_MM = 38                   # side of each panel
COLUMNS_MM = (7, 52, 97, 142)   # left edge of the four panels
TOP_MM = 8                      # top edge of the panels
FONT_PT = 7
EXPORT_DPI = 600
DISPLAY_PERCENTILES = (0.1, 99.9)   # display range of a, b and c (shared), from the stitched image
RATIO_RANGE = (0, 1.2)          # display range of d
TILE_GAP_PX = 24                # white space between the tiles in b
COLOUR_ARROW = '#e66101'        # orange of the PuOr map used in fig 7


# ---- simulation -------------------------------------------------------------------------------------
def chessboard():
    '''scene of the whole mosaic in electrons.'''
    row, col = np.indices((MOSAIC_PX, MOSAIC_PX)) // SQUARE_PX
    return np.where((row + col) % 2 == 0, float(LOW_E), float(HIGH_E))


def snake_by_rows():
    '''(row, column) of every tile in the grid, in acquisition order: left to right, then right to left, ...'''
    order = []
    for row in range(N_TILES):
        cols = range(N_TILES) if row % 2 == 0 else reversed(range(N_TILES))
        order += [(row, col) for col in cols]
    return order


def footprint(row, col):
    '''the dexels of the mosaic that tile (row, col) covers.'''
    return np.s_[row * STEP_PX:row * STEP_PX + TILE_PX, col * STEP_PX:col * STEP_PX + TILE_PX]


def acquire(rng, scene_e, grid):
    '''one exposure per tile, in adu: offset + read noise + poisson(scene). returns (tile, y, x).'''
    signal = np.stack([scene_e[footprint(row, col)] for row, col in grid])
    return OFFSET_ADU + rng.poisson(signal) + rng.normal(0, READ_NOISE_E, signal.shape)


def tile_weight(fusion):
    '''weight of every dexel of a tile in the fusion.'''
    if fusion == 'average':
        return np.ones((TILE_PX, TILE_PX))
    # linear blending: 0 at the tile edge, 1 from one overlap width inwards, so two overlapping tiles sum to 1
    to_edge = np.minimum(np.arange(TILE_PX), np.arange(TILE_PX)[::-1]) + 0.5
    ramp = np.clip(to_edge / OVERLAP_PX, 0, 1)
    return np.outer(ramp, ramp)


def stitch(tiles, grid, weight):
    '''weighted mean of the tiles at their known positions.'''
    total = np.zeros((MOSAIC_PX, MOSAIC_PX))
    total_weight = np.zeros((MOSAIC_PX, MOSAIC_PX))
    for tile, (row, col) in zip(tiles, grid):
        total[footprint(row, col)] += weight * tile
        total_weight[footprint(row, col)] += weight
    return total / total_weight


def expected_variance_ratio(grid, weight):
    '''sum(w^2) / sum(w)^2 over the tiles that cover each dexel, and how many tiles cover it.'''
    sum_w = np.zeros((MOSAIC_PX, MOSAIC_PX))
    sum_w2 = np.zeros((MOSAIC_PX, MOSAIC_PX))
    covering = np.zeros((MOSAIC_PX, MOSAIC_PX), dtype=int)
    for row, col in grid:
        sum_w[footprint(row, col)] += weight
        sum_w2[footprint(row, col)] += weight ** 2
        covering[footprint(row, col)] += 1
    return sum_w2 / sum_w ** 2, covering


def variance_ratio(rng, scene_e, grid, weight, n_frames):
    '''per-dexel variance of the stitched image over n_frames acquisitions, divided by the poisson + read-noise
    model for the dexel's mean.'''
    total = np.zeros((MOSAIC_PX, MOSAIC_PX))
    total_sq = np.zeros((MOSAIC_PX, MOSAIC_PX))
    for _ in range(n_frames):
        signal = stitch(acquire(rng, scene_e, grid), grid, weight) - OFFSET_ADU    # offset removed for precision
        total += signal
        total_sq += signal ** 2
    mean = total / n_frames
    variance = (total_sq - n_frames * mean ** 2) / (n_frames - 1)
    return variance / (mean + READ_NOISE_E ** 2)


# ---- figure -----------------------------------------------------------------------------------------
def set_style():
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': FONT_PT, 'axes.labelsize': FONT_PT,
        'xtick.labelsize': FONT_PT - 1, 'ytick.labelsize': FONT_PT - 1,
        'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',     # keep text editable and as vector
    })


def mm_rect(x, y, w, h):
    '''[left, bottom, width, height] in figure fractions from a rectangle in mm measured from the top left.'''
    return [x / FIG_W_MM, 1 - (y + h) / FIG_H_MM, w / FIG_W_MM, h / FIG_H_MM]


def new_panel(fig, x_mm, letter, title):
    '''square axes without ticks, with its title and bold panel letter.'''
    ax = fig.add_axes(mm_rect(x_mm, TOP_MM, IMAGE_MM, IMAGE_MM))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.4)
    ax.set_title(title, fontsize=FONT_PT, pad=3)
    fig.text((x_mm - 5.5) / FIG_W_MM, 1 - (TOP_MM - 4.5) / FIG_H_MM, letter, fontsize=FONT_PT + 1,
             fontweight='bold', va='top', ha='left')
    return ax


def draw_image(fig, x_mm, letter, img, cmap, display_range, title, bar_label, ticks=None, fmt='{:.0f}'):
    '''image at native dexels with a horizontal calibration bar underneath.'''
    ax = new_panel(fig, x_mm, letter, title)
    lo, hi = display_range
    im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation='none')
    cax = fig.add_axes(mm_rect(x_mm, TOP_MM + IMAGE_MM + 1.5, IMAGE_MM, 1.6))
    cbar = fig.colorbar(im, cax=cax, orientation='horizontal')
    cbar.set_ticks(ticks if ticks is not None else [lo, hi])
    cbar.set_ticklabels([fmt.format(t) for t in cbar.get_ticks()])
    cbar.ax.tick_params(labelsize=FONT_PT - 1, length=1.5, width=0.4, pad=1)
    cbar.outline.set_linewidth(0.4)
    cbar.set_label(bar_label, fontsize=FONT_PT - 1, labelpad=1)


def draw_tiles(fig, x_mm, letter, tiles, grid, display_range, title):
    '''the tiles as acquired, drawn apart, with an arrow from each tile to the next one acquired.'''
    ax = new_panel(fig, x_mm, letter, title)
    ax.spines[:].set_visible(False)
    pitch = TILE_PX + TILE_GAP_PX
    canvas = np.full((N_TILES * pitch - TILE_GAP_PX,) * 2, np.nan)      # nan is left white
    for tile, (row, col) in zip(tiles, grid):
        canvas[row * pitch:row * pitch + TILE_PX, col * pitch:col * pitch + TILE_PX] = tile
    ax.imshow(canvas, cmap='gray', vmin=display_range[0], vmax=display_range[1], interpolation='none')
    centres = [(col * pitch + TILE_PX / 2 - 0.5, row * pitch + TILE_PX / 2 - 0.5) for row, col in grid]
    for start, end in zip(centres[:-1], centres[1:]):
        ax.annotate('', xy=end, xytext=start, arrowprops={
            'arrowstyle': '-|>', 'color': COLOUR_ARROW, 'lw': 1.1, 'mutation_scale': 6, 'shrinkA': 0, 'shrinkB': 0})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-o', '--out', type=Path, default=Path('fig8_out'), help='output folder')
    p.add_argument('--frames', type=int, default=N_FRAMES, help='repeated acquisitions in panel d')
    p.add_argument('--fusion', choices=['average', 'linear'], default='average', help='how overlapping tiles are fused')
    p.add_argument('--formats', nargs='+', default=['pdf', 'tif', 'png'])
    p.add_argument('--show', action='store_true', help='open the figure in a window')
    args = p.parse_args()

    rng = np.random.default_rng(SEED)
    scene = chessboard()
    grid = snake_by_rows()
    weight = tile_weight(args.fusion)
    print(f'{N_TILES} x {N_TILES} tiles of {TILE_PX} dexels, overlap {OVERLAP_PX} dexels ({OVERLAP_PX / TILE_PX:.1%}), '
          f'mosaic {MOSAIC_PX} x {MOSAIC_PX}, fusion: {args.fusion}')

    # one acquisition for a-c, then repeated acquisitions for the noise statistics in d
    tiles = acquire(rng, scene, grid)
    stitched = stitch(tiles, grid, weight)
    ratio = variance_ratio(rng, scene, grid, weight, args.frames)

    # what the fusion should do to the variance, and how many tiles cover each dexel
    expected, covering = expected_variance_ratio(grid, weight)
    table = []
    for k in np.unique(covering):
        region = covering == k
        table.append({'tiles_covering': int(k), 'dexels': int(region.sum()), 'fraction_of_mosaic': region.mean(),
                      'variance_ratio_mean': ratio[region].mean(), 'variance_ratio_sd': ratio[region].std(),
                      'variance_ratio_expected': expected[region].mean()})
        print(f'{k} tile(s): {region.mean():.1%} of the mosaic, variance / model {ratio[region].mean():.3f} '
              f'+- {ratio[region].std():.3f} (expected {expected[region].mean():.3f})')

    set_style()
    fig = plt.figure(figsize=(FIG_W_MM / 25.4, FIG_H_MM / 25.4))
    display_range = tuple(float(v) for v in np.percentile(stitched, DISPLAY_PERCENTILES))
    draw_image(fig, COLUMNS_MM[0], 'a', tiles[0], 'gray', display_range, 'Raw tile', 'Intensity (ADU)')
    draw_tiles(fig, COLUMNS_MM[1], 'b', tiles, grid, display_range,
               f'{N_TILES} × {N_TILES} tiles, {OVERLAP:.0%} overlap')
    draw_image(fig, COLUMNS_MM[2], 'c', stitched, 'gray', display_range, 'Stitched', 'Intensity (ADU)')
    draw_image(fig, COLUMNS_MM[3], 'd', ratio, 'viridis', RATIO_RANGE, 'Noise of the stitched image',
               'Variance / Poisson + read-noise model', ticks=[0, 0.25, 0.5, 1], fmt='{:g}')

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for fmt in args.formats:
        kw = {'pil_kwargs': {'compression': 'tiff_lzw'}} if fmt in ('tif', 'tiff') else {}
        fig.savefig(out / f'fig8_stitching.{fmt}', dpi=EXPORT_DPI, **kw)

    # the exact arrays shown (float32 tiff; b is the stack of tiles in acquisition order), and the numbers of d
    panel_dir = out / 'fig8_panel_data'
    panel_dir.mkdir(exist_ok=True)
    for name, img in (('a_raw_tile', tiles[0]), ('b_tiles', tiles), ('c_stitched', stitched),
                      ('d_variance_ratio', ratio), ('tiles_covering', covering)):
        tifffile.imwrite(panel_dir / f'{name}.tif', img.astype(np.float32))
    with open(out / 'fig8_source_data.csv', 'w') as fh:
        fh.write(','.join(table[0]) + '\n')
        for line in table:
            fh.write(','.join(f'{v:.6g}' for v in line.values()) + '\n')

    provenance = {
        'python': platform.python_version(), 'numpy': np.__version__, 'matplotlib': mpl.__version__,
        'tifffile': tifffile.__version__,
        'seed': SEED, 'tile_px': TILE_PX, 'n_tiles': [N_TILES, N_TILES], 'overlap': OVERLAP, 'overlap_px': OVERLAP_PX,
        'mosaic_px': MOSAIC_PX, 'acquisition_order_row_col': grid, 'fusion': args.fusion,
        'square_px': SQUARE_PX, 'low_e': LOW_E, 'high_e': HIGH_E, 'offset_adu': OFFSET_ADU,
        'camera_gain_adu_per_e': 1.0, 'read_noise_e': READ_NOISE_E, 'n_frames_d': args.frames,
        'variance_ratio_by_tiles_covering': table,
        'display': {'a_b_c_range_adu': display_range, 'percentiles': DISPLAY_PERCENTILES, 'd_range': RATIO_RANGE},
    }
    (out / 'fig8_provenance.json').write_text(json.dumps(provenance, indent=2))
    print(f'saved to {out.resolve()}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()

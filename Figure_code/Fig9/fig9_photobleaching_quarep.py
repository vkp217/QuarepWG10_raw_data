#!/usr/bin/env python
'''fig 9: photobleaching of a time-lapse and its compensation by an exponential fit.

same style as fig 2 and fig 7 (7 pt sans-serif, lowercase bold panel letters, viridis accents), 120 mm wide.
needs numpy, scipy, matplotlib and tifffile.

usage:
    python fig9_photobleaching_quarep.py -o fig9_out
    python fig9_photobleaching_quarep.py --dv /path/to/170515-timelapse_cov15_Vectashield_03_3_R3D.dv -o fig9_out

data: the unprocessed deltavision time-lapse (..._R3D.dv, not the deconvolved _D3D file), 30 time points x 4 channels
x 8 focal planes of 1024 x 1024 dexels. the figure uses one channel (CHANNEL) and one focal plane (Z_PLANE); nothing
is projected, deconvolved or resampled. times, exposure and filters are read from the per-image metadata of the file.

correction: the exponential-fit method of the imagej/fiji 'bleach correction' plugin (miura, f1000research 2020,
doi 10.12688/f1000research.27171.1; BleachCorrection_ExpoFit.java), re-implemented here:
    fit       mean of the whole frame against the 0-based time-point index x, f(x) = a exp(-b x) + c
    correct   frame x multiplied by f(0) / f(x), rounded and saved as 16 bit, as the plugin does on a 16-bit stack.
              no offset is subtracted first, so the camera offset and the background are multiplied as well

panels:
    a  first time point, b  last time point, d  last time point after the correction; same field (CROP) and the
       same linear display range, shown at native dexels without interpolation
    c  frame mean against time point, uncorrected and corrected, with the fit

noise (printed and saved, not plotted): the sample is fixed, so the last two time points show the same structure
and their difference is noise. the variance of that difference is binned by local mean (a photon-transfer curve)
and fitted with a line, before and after the correction. for the uncorrected frames the slope is the camera gain
in adu per electron; the correction multiplies it by the correction factor.
'''
import argparse
import json
import platform
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import scipy
import tifffile
from scipy.ndimage import uniform_filter
from scipy.optimize import curve_fit

# ---- data settings ----------------------------------------------------------------------------------
DV_FILE = Path(__file__).resolve().parents[2] / 'Data' / 'Fig9' / '170515-timelapse_cov15_Vectashield_03_3_R3D.dv'
CHANNEL = 1                     # 0 dapi, 1 fitc (475/523 nm, the channel that bleaches most), 2 tritc, 3 cy5
Z_PLANE = 5                     # focal plane (0-based) of the 8-plane stack; the sharpest of this channel
CROP = (320, 128, 512)          # (first row, first column, size) of the square field shown in a, b and d
NOISE_WINDOW_PX = 9             # local-mean window of the noise estimate
NOISE_BINS = 25                 # equal-count bins of local mean in the photon-transfer curve

# ---- figure settings (match fig 2 and fig 7) --------------------------------------------------------
FIG_W_MM = 120
FIG_H_MM = 136
IMAGE_MM = 50                   # side of each panel
COLUMNS_MM = (8, 66)            # left edge of the two columns
ROWS_MM = (8, 75)               # top edge of the two rows
LETTERS = {'first': 'a', 'last': 'b', 'fit': 'c', 'last_corrected': 'd'}
FONT_PT = 7
EXPORT_DPI = 600
DISPLAY_PERCENTILES = (0.1, 99.9)   # shared display range of a, b and d: low end from b, high end from a
SCALE_BAR_UM = 10
COLOUR_RAW = plt.cm.viridis(0.1)
COLOUR_CORR = plt.cm.viridis(0.6)


# ---- data -------------------------------------------------------------------------------------------
def load_plane(path, channel, z):
    '''time series (time, y, x) of one channel and focal plane of a deltavision file, and its acquisition metadata.
    minimal reader: little-endian, 16-bit, images stored in z -> wavelength -> time order.'''
    header = np.fromfile(path, dtype=np.uint8, count=1024)

    def field(offset, dtype, count=1):
        values = header[offset:offset + count * np.dtype(dtype).itemsize].view(dtype)
        return values.tolist() if count > 1 else values.item()

    nx, ny, n_images = field(0, '<i4', 3)
    pixel_type = field(12, '<i4')                   # 6: unsigned 16 bit
    pixel_size_um = field(40, '<f4', 3)             # x, y, z
    extended_header_bytes = field(92, '<i4')
    byte_order_mark = field(96, '<i2')              # -16224 when the file is little-endian
    n_int, n_float = field(128, '<i2', 2)           # values per image in the extended header
    n_t, image_order = field(180, '<i2', 2)         # 2: z -> wavelength -> time
    n_c = field(196, '<i2')
    emission_nm = field(198, '<i2', 5)
    if (pixel_type, byte_order_mark, image_order) != (6, -16224, 2):
        raise ValueError(f'{path}: expected a little-endian uint16 deltavision file in ZWT order')
    n_z = n_images // (n_t * n_c)

    # extended header: for every image n_int int32 then n_float float32, all 4 bytes wide; keep the floats
    per_image = np.fromfile(path, dtype='<f4', count=n_images * (n_int + n_float), offset=1024)
    per_image = per_image.reshape(n_t, n_c, n_z, n_int + n_float)[:, channel, z, n_int:].astype(np.float64)
    time_s, exposure_s, excitation_nm = per_image[:, 1], per_image[0, 8], per_image[0, 10]

    images = np.memmap(path, dtype='<u2', mode='r', offset=1024 + extended_header_bytes,
                       shape=(n_t, n_c, n_z, ny, nx))
    info = SimpleNamespace(file=Path(path).name, shape_tczyx=list(images.shape), channel=channel, z_plane=z,
                           excitation_nm=excitation_nm, emission_nm=emission_nm[channel], exposure_s=exposure_s,
                           pixel_size_um=pixel_size_um, elapsed_s=np.round(time_s - time_s[0], 3))
    return np.array(images[:, channel, z]), info


# ---- analysis ---------------------------------------------------------------------------------------
def decay(x, a, b, c):
    return a * np.exp(-b * x) + c


def fit_decay(means):
    '''exponential with offset fitted to the frame means against the 0-based time-point index.
    returns (a, b, c) and r squared.'''
    x = np.arange(len(means), dtype=float)
    params, _ = curve_fit(decay, x, means, p0=(means[0] - means[-1], 1 / len(means), means[-1]))
    r2 = 1 - np.sum((means - decay(x, *params)) ** 2) / np.sum((means - means.mean()) ** 2)
    return params, r2


def bleach_correct(stack, params):
    '''every frame multiplied by fit(0) / fit(its time point), then rounded and clipped to 16 bit.
    returns the corrected stack and the factors.'''
    factor = decay(0, *params) / decay(np.arange(len(stack)), *params)
    corrected = np.rint(stack * factor[:, None, None]).clip(0, 65535).astype(np.uint16)
    return corrected, factor


def photon_transfer(frame, repeat):
    '''noise variance of frame against its local mean, in NOISE_BINS equal-count bins, using a second frame of the
    same static scene (repeat). returns the mean and the variance of each bin.'''
    frame = frame.astype(float)
    repeat = repeat.astype(float)
    scale = frame.mean() / repeat.mean()            # brings repeat to the level of frame
    diff = frame - scale * repeat
    diff -= uniform_filter(diff, NOISE_WINDOW_PX)   # slow changes between the two frames are not noise
    local_mean = uniform_filter((frame + scale * repeat) / 2, NOISE_WINDOW_PX)

    edges = np.percentile(local_mean, np.linspace(0.5, 99.5, NOISE_BINS + 1))
    bin_of = np.digitize(local_mean, edges) - 1
    bins = [bin_of == i for i in range(NOISE_BINS)]
    mean = np.array([local_mean[b].mean() for b in bins])
    # the difference carries the noise of both frames, less the part removed with the local mean
    both_frames = 1 + scale ** 2
    kept_by_filter = 1 - 1 / NOISE_WINDOW_PX ** 2
    variance = np.array([diff[b].var() for b in bins]) / both_frames / kept_by_filter
    return mean, variance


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


def add_letter(fig, x_mm, y_mm, letter):
    '''bold panel letter above and to the left of a panel whose top-left corner is at (x_mm, y_mm).'''
    fig.text((x_mm - 5.5) / FIG_W_MM, 1 - (y_mm - 4.5) / FIG_H_MM, letter, fontsize=FONT_PT + 1, fontweight='bold',
             va='top', ha='left')


def clock(seconds):
    '''elapsed time as min:s.'''
    minutes, seconds = divmod(round(seconds), 60)
    return f'{minutes}:{seconds:02d}'


def draw_image(fig, x_mm, y_mm, letter, img, display_range, title, time_label, scale_bar_px=None):
    '''image at native dexels, its time in the corner, and a horizontal calibration bar underneath.'''
    ax = fig.add_axes(mm_rect(x_mm, y_mm, IMAGE_MM, IMAGE_MM))
    lo, hi = display_range
    im = ax.imshow(img, cmap='gray', vmin=lo, vmax=hi, interpolation='none')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.4)
    ax.set_title(title, fontsize=FONT_PT, pad=3)
    ax.text(0.96, 0.04, time_label, transform=ax.transAxes, color='white', fontsize=FONT_PT + 1, fontweight='bold',
            ha='right', va='bottom')
    if scale_bar_px:
        length = scale_bar_px / img.shape[1]            # as a fraction of the panel width
        ax.plot([0.04, 0.04 + length], [0.05, 0.05], transform=ax.transAxes, color='white', lw=1.5,
                solid_capstyle='butt')
        ax.text(0.04 + length / 2, 0.07, f'{SCALE_BAR_UM} µm', transform=ax.transAxes, color='white',
                fontsize=FONT_PT - 1, ha='center', va='bottom')

    cax = fig.add_axes(mm_rect(x_mm, y_mm + IMAGE_MM + 1.5, IMAGE_MM, 1.6))
    cbar = fig.colorbar(im, cax=cax, orientation='horizontal')
    cbar.set_ticks([lo, hi])
    cbar.set_ticklabels([f'{lo:.0f}', f'{hi:.0f}'])
    cbar.ax.tick_params(labelsize=FONT_PT - 1, length=1.5, width=0.4, pad=1)
    cbar.outline.set_linewidth(0.4)
    cbar.set_label('Intensity (ADU)', fontsize=FONT_PT - 1, labelpad=-4)    # sits between the two tick labels
    add_letter(fig, x_mm, y_mm, letter)


def draw_fit(fig, x_mm, y_mm, letter, series, params, r2, interval_s):
    '''frame mean against time point, before and after the correction, with the fit the correction uses.'''
    y_axis_mm = 9                                       # room for the tick labels and the axis label
    ax = fig.add_axes(mm_rect(x_mm + y_axis_mm, y_mm, IMAGE_MM - y_axis_mm, IMAGE_MM))
    x, raw, corrected = series['time_point'], series['mean_uncorrected_adu'], series['mean_corrected_adu']
    ax.plot(x, raw, ls='', marker='o', ms=2.6, color=COLOUR_RAW, mec='white', mew=0.3, label='Uncorrected')
    ax.plot(x, corrected, ls='', marker='o', ms=2.4, mfc='white', mec=COLOUR_CORR, mew=0.7, label='Bleach corrected')
    x_fine = np.linspace(x[0], x[-1], 300)
    ax.plot(x_fine, decay(x_fine, *params), color='black', ls='--', lw=0.7, zorder=1, label=r'Fit, $a\,e^{-bx}+c$')
    ax.set_xlim(-1, len(x))
    span = np.ptp(raw)
    ax.set_ylim(raw.min() - 0.12 * span, corrected.max() + 0.42 * span)     # headroom for the legend
    ax.set_xlabel(f'Time point (every {interval_s:.0f} s)')
    ax.set_ylabel('Frame mean (ADU)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper left', frameon=False, fontsize=FONT_PT - 1, handlelength=2.2, borderaxespad=0.2,
              markerscale=1.2)
    a, b, c = params
    ax.text(0.97, 0.36, f'$a$ = {a:.1f} ADU\n$b$ = {b:.4f}\n$c$ = {c:.1f} ADU\n$R^2$ = {r2:.4f}',
            transform=ax.transAxes, fontsize=FONT_PT - 1, ha='right', va='bottom', linespacing=1.3)
    add_letter(fig, x_mm, y_mm, letter)


# ---- output -----------------------------------------------------------------------------------------
def save_table(path, columns):
    '''csv with one column per entry of the dict.'''
    np.savetxt(path, np.column_stack(list(columns.values())), delimiter=',', header=','.join(columns), comments='',
               fmt='%.8g')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dv', type=Path, default=DV_FILE, help='unprocessed deltavision time-lapse (_R3D.dv)')
    p.add_argument('-o', '--out', type=Path, default=Path('fig9_out'), help='output folder')
    p.add_argument('--formats', nargs='+', default=['pdf', 'tif', 'png'])
    p.add_argument('--show', action='store_true', help='open the figure in a window')
    args = p.parse_args()

    stack, info = load_plane(args.dv, CHANNEL, Z_PLANE)
    n_t = len(stack)
    interval_s = np.diff(info.elapsed_s).mean()
    n_z = info.shape_tczyx[2]
    print(f'{info.file}: channel {CHANNEL} (ex {info.excitation_nm:.0f} / em {info.emission_nm} nm, '
          f'{info.exposure_s * 1e3:.0f} ms), plane {Z_PLANE} of {n_z}, dexel {info.pixel_size_um[0]:.4f} um')
    print(f'{n_t} time points every {interval_s:.1f} s, last at {clock(info.elapsed_s[-1])} min:s, after '
          f'{(n_t - 1) * n_z + Z_PLANE} earlier exposures of this channel')

    # fit and correction, on the mean of the whole frame
    means = stack.mean(axis=(1, 2))
    params, r2 = fit_decay(means)
    corrected, factor = bleach_correct(stack, params)
    series = {      # the numbers of panel c, one row per time point
        'time_point': np.arange(n_t),
        'elapsed_s': info.elapsed_s,
        'mean_uncorrected_adu': means,
        'fit_adu': decay(np.arange(n_t), *params),
        'correction_factor': factor,
        'mean_corrected_adu': corrected.mean(axis=(1, 2)),
    }
    a, b, c = params
    print(f'fit: a = {a:.2f} ADU, b = {b:.5f} per time point, c = {c:.2f} ADU, R^2 = {r2:.4f}')
    print(f'frame mean: {means[0]:.1f} -> {means[-1]:.1f} ADU uncorrected, {series["mean_corrected_adu"][-1]:.1f} ADU '
          f'corrected (last frame x {factor[-1]:.3f})')

    # noise of the last frame before and after the correction, from the last two time points
    noise, noise_curves = {}, {}
    for name, frames in (('uncorrected', stack), ('corrected', corrected)):
        mean, variance = photon_transfer(frames[-1], frames[-2])
        slope, intercept = np.polyfit(mean, variance, 1)
        noise[name] = {'mean_adu': frames[-1].mean(), 'noise_sd_adu': np.sqrt(variance.mean()),
                       'slope_adu_per_e': slope, 'intercept_adu2': intercept, 'darkest_bin_adu': mean[0]}
        noise_curves[f'{name}_mean_adu'] = mean
        noise_curves[f'{name}_variance_adu2'] = variance
        print(f'noise, last frame, {name}: mean {frames[-1].mean():.1f} ADU, s.d. {np.sqrt(variance.mean()):.2f} ADU, '
              f'variance = {slope:.3f} x mean {intercept:+.1f} ADU^2, darkest bin {mean[0]:.0f} ADU')
    before, after = noise['uncorrected'], noise['corrected']
    print(f'corrected / uncorrected: noise s.d. x {after["noise_sd_adu"] / before["noise_sd_adu"]:.3f}, '
          f'variance slope x {after["slope_adu_per_e"] / before["slope_adu_per_e"]:.3f}')

    # the field shown in a, b and d, and its shared display range
    row, col, size = CROP
    field = np.s_[row:row + size, col:col + size]
    images = {'first': stack[0][field], 'last': stack[-1][field], 'last_corrected': corrected[-1][field]}
    display_range = (float(np.percentile(images['last'], DISPLAY_PERCENTILES[0])),
                     float(np.percentile(images['first'], DISPLAY_PERCENTILES[1])))

    # 2 x 2 layout: a and b on top, the fit (c) under a, the corrected last time point (d) under b
    set_style()
    fig = plt.figure(figsize=(FIG_W_MM / 25.4, FIG_H_MM / 25.4))
    (left, right), (top, bottom) = COLUMNS_MM, ROWS_MM
    t_last = clock(info.elapsed_s[-1])
    draw_image(fig, left, top, LETTERS['first'], images['first'], display_range, 'First time point', clock(0),
               scale_bar_px=SCALE_BAR_UM / info.pixel_size_um[0])
    draw_image(fig, right, top, LETTERS['last'], images['last'], display_range, 'Last time point', t_last)
    draw_fit(fig, left, bottom, LETTERS['fit'], series, params, r2, interval_s)
    draw_image(fig, right, bottom, LETTERS['last_corrected'], images['last_corrected'], display_range,
               'Last time point, bleach corrected', t_last)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for fmt in args.formats:
        kw = {'pil_kwargs': {'compression': 'tiff_lzw'}} if fmt in ('tif', 'tiff') else {}
        fig.savefig(out / f'fig9_photobleaching.{fmt}', dpi=EXPORT_DPI, **kw)

    # the exact arrays shown in a, b and d (uint16 tiff), the numbers of panel c, and the noise curves
    panel_dir = out / 'fig9_panel_data'
    panel_dir.mkdir(exist_ok=True)
    for name, img in images.items():
        tifffile.imwrite(panel_dir / f'{LETTERS[name]}_{name}.tif', img)
    save_table(out / 'fig9_source_data.csv', series)
    save_table(out / 'fig9_noise_photon_transfer.csv', noise_curves)

    provenance = {
        'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
        'matplotlib': mpl.__version__, 'tifffile': tifffile.__version__,
        **vars(info), 'mean_interval_s': interval_s,
        'fit': {'model': 'a*exp(-b*x)+c, x = 0-based time point, y = mean of the whole frame',
                'a_adu': a, 'b_per_time_point': b, 'c_adu': c, 'r2': r2},
        'correction': 'frame x multiplied by fit(0)/fit(x), rounded to uint16',
        'correction_factor_last': factor[-1],
        'noise_last_frame': noise,
        'noise_method': {'frames': [n_t - 1, n_t - 2], 'window_px': NOISE_WINDOW_PX, 'bins': NOISE_BINS},
        'display': {'crop_row_col_size': CROP, 'range_adu': display_range, 'percentiles': DISPLAY_PERCENTILES,
                    'scale_bar_um': SCALE_BAR_UM, 'time_labels': 'min:s'},
    }
    # default: numpy arrays and scalars are written as plain lists and numbers
    (out / 'fig9_provenance.json').write_text(json.dumps(provenance, indent=2, default=lambda v: v.tolist()))
    print(f'saved to {out.resolve()}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()

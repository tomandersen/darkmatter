"""Digitize two figures of Gentile, Baes, Famaey & Van Acoleyen 2010 (MNRAS 406, 2493; arXiv:1004.3421),
"Mass models from high-resolution HI data of the dwarf galaxy NGC 1560".

gentile2010_fig10_burkert.png: the Burkert halo mass model (their Fig. 10). Data points with error bars, the best fit (red solid),
  and the Newtonian contributions of the gas disk (short-dashed), stellar disk (dotted) and dark halo (long-dashed).
  It is Fig. 10 and not the NFW or MOND fits (Figs. 11, 12): the long-dashed halo is cored, rising linearly from the centre, and
  the red line is the quadrature sum of the three lines. So the stellar disk is drawn at the Burkert fit's M/L_I = 2.3.
gentile2010_fig4_sigma_HI.png: their Fig. 4, the HI surface density from averaging over ellipses. Filled circles are the northern
  half and empty circles the southern half. HI only: the paper multiplies it by 1.33 for helium afterwards (Sec. 5.1).

How each part is found:
  - axes: fitted to the major tick marks, found from the frame (see FIG*_X_TICKS / FIG*_Y_TICKS)
  - red line: the red pixels, column by column
  - data points: filled black disks, found by a disk-shaped matched filter where the red line (drawn on top) is ignored, then
    each centre refined by a least squares disk fit. Error bars: the 1 px vertical line through the point is followed up and
    down, and its end is the farthest cap (a horizontal line about 12 px wide) along it. The paper's error bars are symmetric.
  - dotted, short-dashed and long-dashed lines: the black ink that is not a data point, error bar, tick or frame is cut into
    connected pieces, and each piece is a dot, short dash or long dash by its length. The pieces of each kind are put into
    one curve, column by column, and the gaps between dashes are filled by linear interpolation.
  - Fig. 4 markers: they overlap heavily, so they are fitted together: every marker is a disk (north) or a ring (south) of
    radius 7.2 px, the two halves share one radial grid of 81 radii, and the y of each marker is found by drawing all of them
    and minimising the squared difference to the figure, one marker at a time, for a few sweeps. The grid (origin 458.0 px,
    spacing 8.405 px = 0.1255 kpc, about 7.5" at 3.45 Mpc) was found by fitting isolated markers and then scanning it.

Writes gentile2010_digitized.txt (all the digitized values, in kpc, km/s and Msun/pc^2) and, for checking,
digitized_overlay_fig10.png and digitized_overlay_fig4.png, the digitized values drawn over the figures.

  ../.venv/bin/python digitize_gentile2010.py
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
FIG10 = HERE / "gentile2010_fig10_burkert.png"
FIG4 = HERE / "gentile2010_fig4_sigma_HI.png"
DATA_FILE = HERE / "gentile2010_digitized.txt"
OVERLAY10 = HERE / "digitized_overlay_fig10.png"
OVERLAY4 = HERE / "digitized_overlay_fig4.png"

# Frames: (left, top, right, bottom), the inside edges of the box. Ticks: (pixel, value) of the major tick marks
FIG10_FRAME = (291, 183, 1577, 1170)
FIG10_X_TICKS = [(291.0, 0), (525.0, 2), (759.5, 4), (993.5, 6), (1227.5, 8), (1461.5, 10)]
FIG10_Y_TICKS = [(1170.0, 0), (973.0, 20), (775.0, 40), (577.5, 60), (379.5, 80), (183.0, 100)]
FIG4_FRAME = (458, 201, 1194, 594)
FIG4_X_TICKS = [(458.5, 0), (591.5, 2), (726.5, 4), (860.5, 6), (994.5, 8), (1128.5, 10)]
FIG4_Y_TICKS = [(594.0, 0), (463.5, 5), (331.5, 10), (201.0, 15)]

DOT_RADIUS = 5.5  # Fig. 10 data points
MARKER_RADIUS = 7.2  # Fig. 4 markers: disk radius, and the ring's centre line
RING_HALF_WIDTH = 0.8
FIG4_GRID = (458.0, 8.405, 81)  # x of the first marker, spacing, number of radii
# Radii of the Fig. 10 data points: the high resolution points every 0.1255 kpc, and the last four, from the low resolution
# cube, every 0.5 kpc. Fitted to the points that are found directly; used to look for the ones the red line hides
RC_GRID = np.r_[0.246 + 0.1255 * np.arange(59), [8.03, 8.53, 9.03, 9.53]]
FIG4_SWEEPS = 6


def axis(ticks):
    """Linear pixel -> value map fitted to the ticks, and its inverse."""
    p, v = np.array(ticks, dtype=float).T
    a, b = np.polyfit(p, v, 1)
    return (lambda px: a * np.asarray(px) + b), (lambda val: (np.asarray(val) - b) / a)


def load(path):
    rgb = np.array(Image.open(path).convert("RGB")).astype(float)
    return rgb, rgb.mean(axis=2)


def red_mask(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 150) & (g < 130) & (b < 130) & (r - g > 60)


def disk(radius):
    h = int(np.ceil(radius))
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    return (xx ** 2 + yy ** 2) <= radius ** 2


def tick_mask(shape, frame, x_ticks, y_ticks, x_step, y_step, major_depth, minor_depth):
    """Pixels of the frame and of every tick mark, to be ignored. x_ticks, y_ticks: the major ticks (pixel, value); minor
    ticks are every x_step / y_step in value between them. major_depth, minor_depth: the measured tick lengths in px."""
    left, top, right, bottom = frame
    m = np.zeros(shape, bool)
    m[top - 3:top + 3, :] = m[bottom - 3:bottom + 4, :] = True
    m[:, left - 3:left + 3] = m[:, right - 3:right + 4] = True
    for ticks, step, vertical in ((x_ticks, x_step, True), (y_ticks, y_step, False)):
        value_of_px, px_of_value = axis(ticks)
        majors = [v for _, v in ticks]
        lo, hi = sorted(value_of_px([left, right] if vertical else [bottom, top]))
        for v in np.arange(np.ceil(lo / step) * step, hi + step / 2, step):
            depth = (major_depth if np.isclose(v, majors).any() else minor_depth) + 2
            i = int(round(float(px_of_value(v))))
            if vertical:
                m[bottom - depth:bottom + 1, i - 2:i + 3] = m[top:top + depth, i - 2:i + 3] = True
            else:
                m[i - 2:i + 3, left:left + depth] = m[i - 2:i + 3, right - depth:right + 1] = True
    return m


# ------------------------------------------------------------------------------------------------ Fig. 10
def red_line(rgb, frame, r_of_px, v_of_px):
    left, top, right, bottom = frame
    red = red_mask(rgb)
    xs, ys = [], []
    for x in range(left + 3, right - 2):
        col = np.where(red[top:bottom, x])[0]
        if len(col) >= 3:
            xs.append(x)
            ys.append(top + col.mean())
    return r_of_px(np.array(xs)), v_of_px(np.array(ys)), np.array(xs), np.array(ys)


def find_data_points(gray, red, ignore, frame):
    """Centres (x, y) of the filled black data points. The red line is drawn over them, so red pixels count as unknown."""
    left, top, right, bottom = frame
    dark = (gray < 110) & ~red & ~ignore
    known = (~red & ~ignore).astype(float)
    k = disk(4.5).astype(float)
    n_dark = ndi.convolve(dark.astype(float), k, mode="constant")
    n_known = ndi.convolve(known, k, mode="constant")
    score = np.where(n_known > 0.35 * k.sum(), n_dark / np.maximum(n_known, 1), 0)
    score[:, :left + 4] = score[:, right - 4:] = 0
    score[:top + 4] = score[bottom - 4:] = 0
    peaks = (score == ndi.maximum_filter(score, size=9)) & (score > 0.93)
    lab, n = ndi.label(peaks)
    centres = ndi.center_of_mass(peaks, lab, range(1, n + 1))

    # refine: least squares disk fit, red pixels not counted
    darkness = np.clip((235 - gray) / 195, 0, 1)
    points = []
    for cy, cx in centres:
        h = 9
        Y, X = np.mgrid[int(cy) - h:int(cy) + h + 1, int(cx) - h:int(cx) + h + 1]
        D = darkness[Y, X]
        W = (~red[Y, X]).astype(float)

        def err(p):
            m = np.clip(DOT_RADIUS + 0.5 - np.hypot(X - p[0], Y - p[1]), 0, 1)
            return np.sum(W * (m - D) ** 2)

        res = minimize(err, [cx, cy], method="Nelder-Mead", options=dict(xatol=0.05, fatol=1e-4))
        points.append(tuple(res.x))
    # drop duplicates (two peaks on one point)
    points.sort()
    merged = []
    for p in points:
        if merged and np.hypot(p[0] - merged[-1][0], p[1] - merged[-1][1]) < 4:
            continue
        merged.append(p)
    return merged


def error_bar(gray, red, x, y, frame):
    """Top and bottom pixel rows of the error bar through the data point at (x, y). Also says if a cap was found at each end."""
    left, top, right, bottom = frame
    ink = (gray < 200) | red
    # the bar column: the column near x with the most ink just outside the point
    best, bar_x = -1, int(round(x))
    for c in range(int(round(x)) - 2, int(round(x)) + 3):
        n = ink[int(y) - 30:int(y) - 6, c].sum() + ink[int(y) + 7:int(y) + 31, c].sum()
        if n > best:
            best, bar_x = n, c
    ends, caps = [], []
    for step in (-1, 1):
        yy = int(round(y)) + step * int(DOT_RADIUS + 1)
        gap, last_ink = 0, yy
        run = []
        while top + 2 < yy < bottom - 2:
            if ink[yy, bar_x]:
                gap = 0
                last_ink = yy
                run.append(yy)
            else:
                gap += 1
                if gap > 1:
                    break
            yy += step
        # the farthest row in the run that looks like a cap: ink across bar_x +- 5, and not just the red line
        cap = None
        for row in run[::-1]:
            for rr in (row, row + step, row - step):
                seg_ink = ink[rr, bar_x - 5:bar_x + 6]
                seg_red = red[rr, bar_x - 5:bar_x + 6]
                if seg_ink.sum() >= 9 and seg_red.sum() < 5:
                    cap = row
                    break
            if cap is not None:
                break
        ends.append(cap if cap is not None else last_ink)
        caps.append(cap is not None)
    return bar_x, ends[0], ends[1], caps


def model_lines(gray, red, ignore, points, frame):
    """Ink pixels of the dotted, short-dashed and long-dashed lines, sorted by the length of the piece they are in."""
    left, top, right, bottom = frame
    dark = (gray < 130) & ~ignore
    # remove data points (with a margin) and their error bars
    rm = np.zeros_like(dark)
    Y, X = np.mgrid[0:dark.shape[0], 0:dark.shape[1]]
    for p in points:
        x, y, bar_x, y_top, y_bot = p
        sl = (slice(int(y) - 10, int(y) + 11), slice(int(x) - 10, int(x) + 11))
        rm[sl] |= np.hypot(X[sl] - x, Y[sl] - y) <= DOT_RADIUS + 2.0
        rm[y_top - 2:y_bot + 3, bar_x] = True
        rm[y_top - 2:y_top + 3, bar_x - 7:bar_x + 8] = True  # caps
        rm[y_bot - 2:y_bot + 3, bar_x - 7:bar_x + 8] = True
    line = dark & ~rm & ~red
    line[:top + 3] = line[bottom - 2:] = False
    line[:, :left + 3] = line[:, right - 2:] = False
    # an error bar is 1 px wide: open with a 2x2 square to drop what is left of them
    line = ndi.binary_opening(line, structure=np.ones((2, 2), bool))
    lab, n = ndi.label(line, structure=np.ones((3, 3)))
    kinds = {"dotted": [], "short": [], "long": []}
    leftovers = []
    objs = ndi.find_objects(lab)
    for i, sl in enumerate(objs):
        ys, xs = np.where(lab[sl] == i + 1)
        ys = ys + sl[0].start
        xs = xs + sl[1].start
        if len(xs) < 6:
            continue
        # length along the piece: extent along its principal axis. Measured: dots are about 4.4 px long with 11 pixels,
        # short dashes 22 px and long dashes 55 px, all about 2.8 px wide. Leftovers of error bars are under 1.8 px wide
        w, v = np.linalg.eigh(np.cov(np.vstack([xs, ys])))
        proj = np.vstack([xs - xs.mean(), ys - ys.mean()]).T @ v[:, -1]
        length = proj.max() - proj.min() + 1
        width = len(xs) / length
        if not 2.0 <= width <= 4.0:
            continue
        if length <= 6.5 and len(xs) <= 16:
            kinds["dotted"].append((xs, ys))
        elif 15 <= length <= 27:
            kinds["short"].append((xs, ys))
        elif 30 <= length <= 60:
            kinds["long"].append((xs, ys))
        else:
            leftovers.append((xs, ys))
    # the dotted line has dense, small pieces, so a stray one stands out; the dashes are spaced wider and curve more
    # (and their end dashes curve, so are not judged against the next two)
    kinds = {k: drop_outliers(v, tolerance=6.0, judge_ends=True) if k == "dotted" else drop_outliers(v, tolerance=15.0, judge_ends=False)
             for k, v in kinds.items()}

    # Second pass: pieces of dashes cut short by a tick mark, a data point or another line, and pieces where two lines
    # touch, go to the line they lie on, if exactly one line passes within 4 px of all their pixels
    x_all = np.arange(left, right + 1)
    curves = {k: curve_from_pieces(v, x_all) for k, v in kinds.items()}
    unassigned = []
    for xs, ys in leftovers:
        if xs.max() - xs.min() < 2:
            unassigned.append((xs, ys))
            continue
        near = []
        for k, c in curves.items():
            cy = c[xs - left]
            if not np.isnan(cy).any() and np.all(np.abs(ys - cy) <= 4):
                near.append(k)
        if len(near) == 1:
            kinds[near[0]].append((xs, ys))
            continue
        unassigned.append((xs, ys))

    # Third pass: the first and last dash of a line can be cut short (by the frame, a tick, or where the line stops), so a
    # leftover piece that carries a line on past its end, starting within 20 px of it in x and 10 px + the gap in y,
    # goes to that line
    changed = True
    while changed:
        changed = False
        for k in kinds:
            c = curve_from_pieces(kinds[k], x_all)
            ok = np.where(~np.isnan(c))[0]
            if not len(ok):
                continue
            x_lo, x_hi = x_all[ok[0]], x_all[ok[-1]]
            y_lo, y_hi = c[ok[0]], c[ok[-1]]
            for j, (xs, ys) in enumerate(unassigned):
                gap_left = x_lo - xs.max()
                gap_right = xs.min() - x_hi
                if 0 < gap_left <= 20 and abs(ys[xs == xs.max()].mean() - y_lo) <= 10 + gap_left:
                    pass
                elif 0 < gap_right <= 20 and abs(ys[xs == xs.min()].mean() - y_hi) <= 10 + gap_right:
                    pass
                else:
                    continue
                kinds[k].append(unassigned.pop(j))
                changed = True
                break
    return kinds


def drop_outliers(pieces, tolerance=6.0, judge_ends=True):
    """Drops pieces that are not on the line the others make, worst first, one at a time: a piece's mean y is compared to
    the line through the nearest piece on each side (or the two nearest on one side, at the ends, if judge_ends)."""
    pieces = sorted(pieces, key=lambda p: p[0].mean())
    while len(pieces) > 3:
        cx = np.array([p[0].mean() for p in pieces])
        cy = np.array([p[1].mean() for p in pieces])
        dev = np.zeros(len(pieces))
        for i in range(len(pieces)):
            if 0 < i < len(pieces) - 1:
                a, b = i - 1, i + 1
            elif not judge_ends:
                continue
            elif i == 0:
                a, b = 1, 2
            else:
                a, b = i - 2, i - 1
            if cx[b] == cx[a]:
                continue
            dev[i] = abs(cy[i] - (cy[a] + (cy[b] - cy[a]) * (cx[i] - cx[a]) / (cx[b] - cx[a])))
        worst = int(np.argmax(dev))
        if dev[worst] <= tolerance:
            break
        del pieces[worst]
    return pieces


def curve_from_pieces(pieces, x_grid):
    """One y per column from the pieces of a line, the gaps between pieces filled linearly. nan outside the line."""
    col = {}
    for xs, ys in pieces:
        for x in np.unique(xs):
            col.setdefault(x, []).extend(ys[xs == x])
    if not col:
        return np.full(len(x_grid), np.nan)
    cx = np.array(sorted(col))
    cy = np.array([np.mean(col[x]) for x in cx])
    y = np.interp(x_grid, cx, cy)
    y[(x_grid < cx.min()) | (x_grid > cx.max())] = np.nan
    return y


def digitize_fig10():
    rgb, gray = load(FIG10)
    r_of_px, px_of_r = axis(FIG10_X_TICKS)
    v_of_px, px_of_v = axis(FIG10_Y_TICKS)
    red = red_mask(rgb)
    ignore = tick_mask(gray.shape, FIG10_FRAME, FIG10_X_TICKS, FIG10_Y_TICKS, 0.5, 5, major_depth=46, minor_depth=23)

    pts = find_data_points(gray, red, ignore, FIG10_FRAME)
    points = []
    for x, y in pts:
        bar_x, y_top, y_bot, caps = error_bar(gray, red, x, y, FIG10_FRAME)
        points.append((x, y, bar_x, y_top, y_bot, caps, False))

    # Points the red line hides completely: the found ones lie on a regular grid, so look for an error bar at each empty
    # grid radius. The bar runs through the red line, and the point is at the middle of its two caps (the bars are symmetric)
    rl_r, rl_v, rl_x, rl_y = red_line(rgb, FIG10_FRAME, r_of_px, v_of_px)
    found_x = np.array([p[0] for p in points])
    for r in RC_GRID:
        x = float(px_of_r(r))
        if np.min(np.abs(found_x - x)) < 5:
            continue
        y = float(np.interp(x, rl_x, rl_y))
        bar_x, y_top, y_bot, caps = error_bar(gray, red, x, y, FIG10_FRAME)
        if all(caps) and y_bot - y_top > 2 * (DOT_RADIUS + 4):
            points.append((bar_x, (y_top + y_bot) / 2, bar_x, y_top, y_bot, caps, True))
            print(f"  hidden point at R = {r:.3f} kpc found from its error bar")
        else:
            print(f"  no point at R = {r:.3f} kpc")
    points.sort()

    kinds = model_lines(gray, red, ignore, [p[:5] for p in points], FIG10_FRAME)
    left, top, right, bottom = FIG10_FRAME
    x_grid = np.arange(left + 3, right - 2)
    lines = {k: curve_from_pieces(v, x_grid) for k, v in kinds.items()}

    out = dict(
        R=r_of_px([p[0] for p in points]), V=v_of_px([p[1] for p in points]),
        eV_up=v_of_px([p[3] for p in points]) - v_of_px([p[1] for p in points]),
        eV_down=v_of_px([p[1] for p in points]) - v_of_px([p[4] for p in points]),
        caps=[p[5] for p in points], hidden=[p[6] for p in points],
        line_r=r_of_px(x_grid), stars=v_of_px(lines["dotted"]), gas=v_of_px(lines["short"]), halo=v_of_px(lines["long"]),
        red_r=rl_r, red_v=rl_v, raw=dict(points=points, x_grid=x_grid, lines=lines, rl_x=rl_x, rl_y=rl_y, kinds=kinds),
    )
    return out


# ------------------------------------------------------------------------------------------------ Fig. 4
def marker_stamp(kind, fx, fy, h=10):
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1].astype(float)
    r = np.hypot(xx - fx, yy - fy)
    if kind == "filled":
        return np.clip(MARKER_RADIUS + 0.5 - r, 0, 1)
    return np.clip(RING_HALF_WIDTH + 0.5 - np.abs(r - MARKER_RADIUS), 0, 1)


def digitize_fig4():
    rgb, gray = load(FIG4)
    d = np.clip((235 - gray) / 195, 0, 1)
    left, top, right, bottom = FIG4_FRAME
    r_of_px, px_of_r = axis(FIG4_X_TICKS)
    s_of_px, px_of_s = axis(FIG4_Y_TICKS)
    care = np.zeros_like(d, bool)
    care[top + 3:bottom - 2, left + 3:right - 2] = True
    care &= ~tick_mask(d.shape, FIG4_FRAME, FIG4_X_TICKS, FIG4_Y_TICKS, 0.5, 1, major_depth=27, minor_depth=13)

    x0, dx, n = FIG4_GRID
    xs = x0 + dx * np.arange(n)
    ys = {"filled": np.full(n, np.nan), "empty": np.full(n, np.nan)}
    h = 10

    def render(skip=None):
        m = np.zeros_like(d)
        for kind in ys:
            for k in range(n):
                if (kind, k) == skip or np.isnan(ys[kind][k]):
                    continue
                xi, yi = int(round(xs[k])), int(round(ys[kind][k]))
                s = marker_stamp(kind, xs[k] - xi, ys[kind][k] - yi, h)
                sl = m[yi - h:yi + h + 1, xi - h:xi + h + 1]
                np.maximum(sl, s, out=sl)
        return m

    candidates = np.arange(top + 2, bottom - 1, 0.5)
    for sweep in range(FIG4_SWEEPS):
        for kind in ("filled", "empty"):
            for k in range(n):
                others = render(skip=(kind, k))
                xi = int(round(xs[k]))
                best = None
                for y in candidates:
                    yi = int(round(y))
                    s = marker_stamp(kind, xs[k] - xi, y - yi, h)
                    sl = (slice(yi - h, yi + h + 1), slice(xi - h, xi + h + 1))
                    o, dd, c = others[sl], d[sl], care[sl]
                    err = np.sum(c * ((np.maximum(o, s) - dd) ** 2 - (o - dd) ** 2))
                    if best is None or err < best[0]:
                        best = (err, y)
                ys[kind][k] = best[1]
        print(f"  Fig. 4 sweep {sweep}: squared residual {np.sum(care * (render() - d) ** 2):.1f}")
    return dict(R=r_of_px(xs), north=s_of_px(ys["filled"]), south=s_of_px(ys["empty"]), raw=dict(xs=xs, ys=ys))


# ------------------------------------------------------------------------------------------------ output
def overlays(f10, f4):
    im = Image.open(FIG10).convert("RGB")
    dr = ImageDraw.Draw(im)
    raw = f10["raw"]
    for x, y, bar_x, y_top, y_bot, caps, hidden in raw["points"]:
        dr.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 0, 255) if hidden else (0, 200, 255))
        for yy, cap in ((y_top, caps[0]), (y_bot, caps[1])):
            dr.line((bar_x - 9, yy, bar_x + 9, yy), fill=(0, 200, 255) if cap else (255, 0, 255), width=2)
    colours = {"dotted": (230, 140, 0), "short": (0, 170, 0), "long": (40, 90, 255)}
    for k, col in colours.items():
        y = raw["lines"][k]
        ok = ~np.isnan(y)
        dr.line(list(zip(raw["x_grid"][ok], y[ok])), fill=col, width=2)
    dr.line(list(zip(raw["rl_x"], raw["rl_y"])), fill=(255, 255, 0), width=1)
    im.save(OVERLAY10)

    im = Image.open(FIG4).convert("RGB")
    dr = ImageDraw.Draw(im)
    xs, ys = f4["raw"]["xs"], f4["raw"]["ys"]
    for k in range(len(xs)):
        x, a, b = xs[k], ys["filled"][k], ys["empty"][k]
        dr.ellipse((x - 2, a - 2, x + 2, a + 2), fill=(255, 0, 0))
        dr.ellipse((x - MARKER_RADIUS, b - MARKER_RADIUS, x + MARKER_RADIUS, b + MARKER_RADIUS), outline=(0, 140, 255))
        dr.ellipse((x - 2, b - 2, x + 2, b + 2), fill=(0, 140, 255))
    im.save(OVERLAY4)


def write(f10, f4):
    with open(DATA_FILE, "w") as f:
        f.write("# Digitized from Gentile, Baes, Famaey & Van Acoleyen 2010, MNRAS 406, 2493 (arXiv:1004.3421), NGC 1560, D = 3.45 Mpc\n")
        f.write("# by digitize_gentile2010.py. Read precision about 0.01 kpc and 0.1 km/s (1 px), 0.04 Msun/pc^2 (1 px)\n#\n")
        f.write("# [rotation_curve] Fig. 10 data points. eV_up / eV_down: the two halves of the error bar, cap_up / cap_down: 1 if a\n")
        f.write("# cap was found at that end, 0 if the end is hidden (then it is where the bar's ink stops). hidden: 1 if the red\n")
        f.write("# line covers the point, and V is the middle of its error bar\n")
        f.write("# R_kpc  V_kms  eV_up  eV_down  cap_up  cap_down  hidden\n")
        for i in np.argsort(f10["R"]):
            f.write(f"{f10['R'][i]:6.3f} {f10['V'][i]:6.2f} {f10['eV_up'][i]:5.2f} {f10['eV_down'][i]:5.2f} "
                    f"{int(f10['caps'][i][0])} {int(f10['caps'][i][1])} {int(f10['hidden'][i])}\n")
        f.write("#\n# [mass_model_lines] Fig. 10 lines, every 0.02 kpc. nan where the line is not drawn.\n")
        f.write("# Vgas: gas disk (HI x 1.33). Vstar: stellar disk at the Burkert fit's M/L_I = 2.3. Vhalo: Burkert halo. Vfit: red total.\n")
        f.write("# R_kpc  Vgas  Vstar  Vhalo  Vfit\n")
        for r in np.arange(0.02, 9.801, 0.02):
            vals = [np.interp(r, f10["line_r"], f10[k], left=np.nan, right=np.nan) for k in ("gas", "stars", "halo")]
            vals.append(np.interp(r, f10["red_r"], f10["red_v"], left=np.nan, right=np.nan))
            f.write(f"{r:5.2f} " + " ".join(f"{v:6.2f}" for v in vals) + "\n")
        f.write("#\n# [sigma_HI] Fig. 4, HI surface density in Msun/pc^2 (no helium), northern (filled) and southern (empty) halves\n")
        f.write("# R_kpc  Sigma_north  Sigma_south\n")
        for r, a, b in zip(f4["R"], f4["north"], f4["south"]):
            f.write(f"{r:6.3f} {a:6.3f} {b:6.3f}\n")


def main():
    print("Fig. 10 ...")
    f10 = digitize_fig10()
    print(f"  {len(f10['R'])} data points, uncapped ends: {sum(not c for p in f10['caps'] for c in p)}")
    print("Fig. 4 ...")
    f4 = digitize_fig4()
    overlays(f10, f4)
    write(f10, f4)
    print(f"Wrote {DATA_FILE.name}, {OVERLAY10.name}, {OVERLAY4.name}")


if __name__ == "__main__":
    main()

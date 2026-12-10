"""Draw the manuscript's Figure 3 from archived CAMS grid-cell pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from reportlab.lib.colors import CMYKColor, HexColor, rgb2cmyk
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


PAIR_COLUMNS = ("CAMS", "FY-4A", "FY-3C", "Bicubic", "DRCT")
METHODS = ("FY-4A", "DRCT", "Bias-corrected DRCT")
STYLES = {
    "FY-4A": ("#E69F00", 1.05),
    "DRCT": ("#56B4E9", 1.15),
    "Bias-corrected DRCT": ("#009E73", 1.15),
}
WIDTH, HEIGHT = 160 * mm, 66.56 * mm
# Panel positions and stroke weights are specified in the original 125 mm
# layout. The final text sizes are in points on the 160 mm page.
LAYOUT_WIDTH = 125 * mm
SCALE = WIDTH / LAYOUT_WIDTH
STROKE_FACTOR = 0.7 * 0.9 * 0.9
FONT = "Figure3Times"
INK, LABEL_INK = "#24282D", HexColor("#4F5054")
PLOT_BOTTOM, PLOT_TOP = 25, 110
ERROR_LIMIT, DENSITY_LIMIT = 500, 6
BANDWIDTH = 10.0
DPI = 600


def load_errors(pair_dir, report):
    calibration = report["calibration"]
    evaluation = report["evaluation"]
    if (calibration["year"], evaluation["year"], calibration["correction"],
            calibration["slope"]) != (2018, 2019, "additive", 1.0):
        raise ValueError("Expected the 2018 additive calibration and 2019 evaluation report")
    offset = calibration["intercept_w_m2"]
    if not np.isfinite(offset):
        raise ValueError("The additive correction must be finite")

    blocks = []
    for path in sorted(pair_dir.glob("2019-*.npz")):
        with np.load(path, allow_pickle=False) as day:
            rows = day["values"]
            if (tuple(day["columns"]) != PAIR_COLUMNS or rows.ndim != 2
                    or rows.shape[1] != len(PAIR_COLUMNS) or not np.isfinite(rows).all()):
                raise ValueError(f"Invalid paired values or column order in {path}")
            blocks.append(rows[:, (0, 1, 4)])
    if not blocks:
        raise FileNotFoundError(f"No 2019 paired grids in {pair_dir}")

    cams, fy4a, drct = np.concatenate(blocks).T
    if cams.size != evaluation["n"]:
        raise ValueError("The 2019 pair count differs from the archived evaluation")
    errors = dict(zip(METHODS, (fy4a - cams, drct - cams, drct + offset - cams), strict=True))
    for method, error in errors.items():
        stats = evaluation["results"][method]
        recorded = [stats["mbe"], stats["rmse"], stats["mae"]]
        measured = [error.mean(), np.sqrt(np.mean(error**2)), np.mean(np.abs(error))]
        if not np.allclose(measured, recorded, rtol=0, atol=1e-8):
            raise ValueError(f"The 2019 errors for {method} differ from the archived evaluation")
    return errors, offset


def density(errors):
    """Gaussian-smoothed probability density on 1 W/m² histogram bins."""
    low = int(np.floor(errors.min() - 6 * BANDWIDTH))
    high = int(np.ceil(errors.max() + 6 * BANDWIDTH))
    edges = np.arange(low, high + 1, dtype=np.float64)
    counts, _ = np.histogram(errors, bins=edges)
    distance = np.arange(-6 * BANDWIDTH, 6 * BANDWIDTH + 1)
    kernel = np.exp(-0.5 * (distance / BANDWIDTH)**2)
    kernel /= kernel.sum()
    heights = np.convolve(counts / errors.size, kernel, mode="same")
    if not np.isclose(heights.sum(), 1):
        raise ValueError("The full probability density must integrate to one")
    return edges[:-1] + 0.5, heights


def density_crossings(curve, level):
    x, probability = curve
    y = 1000 * probability
    first, last = np.flatnonzero(y >= level)[[0, -1]]
    left = np.interp(level, y[first - 1:first + 1], x[first - 1:first + 1])
    right = np.interp(level, [y[last + 1], y[last]], [x[last + 1], x[last]])
    return left, right


def print_color(value):
    rgb = HexColor(value)
    return CMYKColor(*rgb2cmyk(rgb.red, rgb.green, rgb.blue))


def stroke(pdf, color, width, dash=()):
    pdf.setStrokeColor(print_color(color))
    pdf.setLineWidth(width * STROKE_FACTOR)
    pdf.setDash(dash)


def label(pdf, text, x, y, align="left", size=8):
    pdf.setFont(FONT, size / SCALE)
    pdf.setFillColor(LABEL_INK)
    draw = {"left": pdf.drawString, "center": pdf.drawCentredString, "right": pdf.drawRightString}
    draw[align](x, y, text)


def unit_label(pdf, parts, x, y):
    widths = [pdfmetrics.stringWidth(text, FONT, size / SCALE) for text, size in parts]
    start = x - sum(widths) / 2
    for (text, size), width in zip(parts, widths, strict=True):
        rise = 3 / SCALE if size == 6 else 0
        label(pdf, text, start, y + rise, size=size)
        start += width


def arrow(pdf, x1, y1, x2, y2, color=INK, gap=0, head=4):
    delta = np.array((x2 - x1, y2 - y1), dtype=float)
    motion = delta / np.linalg.norm(delta)
    tip = np.array((x2, y2)) - gap * motion
    normal = np.array((-motion[1], motion[0]))
    stroke(pdf, color, .65)
    pdf.line(x1, y1, *tip)
    for side in (-1, 1):
        end = tip - head * motion + side * (head / 2.3) * normal
        pdf.line(*tip, *end)


def legend_entry(pdf, method, left, baseline):
    stroke(pdf, *STYLES[method])
    pdf.line(left, baseline + 2, left + 10, baseline + 2)
    label(pdf, method, left + 13, baseline)


def draw_panel(pdf, left, right, title, methods, operation, curves, means, show_contraction=False):
    def xpos(error):
        return left + (error + ERROR_LIMIT) * (right - left) / (2 * ERROR_LIMIT)

    def ypos(scaled_density):
        return PLOT_BOTTOM + scaled_density * (PLOT_TOP - PLOT_BOTTOM) / DENSITY_LIMIT

    label(pdf, title, left, 134)
    legend_entry(pdf, methods[0], left, 121)
    start, end = (left + 40, left + 90) if show_contraction else (left + 35, left + 73)
    label(pdf, operation, (start + end) / 2, 126, align="center")
    arrow(pdf, start, 120.5, end, 120.5, head=2.7)
    legend_entry(pdf, methods[1], end + 6, 121)

    for tick in (2, 4, 6):
        stroke(pdf, "#E0E3E6", .5)
        pdf.line(left, ypos(tick), right, ypos(tick))
    origin_x = xpos(0)
    arrow(pdf, origin_x, PLOT_BOTTOM, origin_x, PLOT_TOP + 3, color="#525962", head=3)

    pdf.saveState()
    clip = pdf.beginPath()
    clip.rect(left, PLOT_BOTTOM, right - left, PLOT_TOP - PLOT_BOTTOM)
    pdf.clipPath(clip, stroke=0, fill=0)
    for method in methods:
        x, probability = curves[method]
        inside = (x >= -ERROR_LIMIT - 2) & (x <= ERROR_LIMIT + 2)
        points = iter(zip(xpos(x[inside]), ypos(1000 * probability[inside]), strict=True))
        path = pdf.beginPath()
        path.moveTo(*next(points))
        for point in points:
            path.lineTo(*point)
        stroke(pdf, *STYLES[method])
        pdf.drawPath(path)
    pdf.restoreState()

    arrow(pdf, left, PLOT_BOTTOM, right + 3.5, PLOT_BOTTOM, head=3)
    for tick in (2, 4, 6):
        y = ypos(tick)
        stroke(pdf, "#525962", .5)
        pdf.line(origin_x - 2.4, y, origin_x, y)
        label(pdf, str(tick), origin_x - 4.3, y - 2, align="right")
    for tick in (-500, -250, 0, 250, 500):
        x = xpos(tick)
        pdf.line(x, PLOT_BOTTOM, x, PLOT_BOTTOM - 2)
        label(pdf, str(tick).replace("-", "−"), x, PLOT_BOTTOM - 9, align="center")

    if show_contraction:
        level = 1.10
        outer = density_crossings(curves[methods[0]], level)
        inner = density_crossings(curves[methods[1]], level)
        if not outer[0] < inner[0] < inner[1] < outer[1]:
            raise ValueError("The plotted density crossings do not show inward movement")
        for source, target in zip(outer, inner, strict=True):
            arrow(pdf, xpos(source), ypos(level), xpos(target), ypos(level),
                  color="#3E4852", gap=.6, head=2.5)

    annotation_y = PLOT_TOP - 8
    arrow_y = annotation_y + 1.8
    panel_means = [means[method] for method in methods]
    for mean, method in zip(panel_means, methods, strict=True):
        x = xpos(mean)
        color = STYLES[method][0]
        stroke(pdf, color, .65, (1.5, 1.9))
        pdf.line(x, PLOT_BOTTOM + 1.6, x, arrow_y - 1.5)
        pdf.setFillColor(print_color(color))
        pdf.circle(x, PLOT_BOTTOM, 1.05, fill=1, stroke=0)
    before_x, after_x = map(xpos, panel_means)
    arrow(pdf, before_x, arrow_y, after_x, arrow_y, head=min(2.2, abs(after_x - before_x) * .65))
    lower, upper = sorted(panel_means)
    label(pdf, f"{lower:+.2f}".replace("-", "−"), xpos(lower) - 3, annotation_y, align="right")
    label(pdf, f"{upper:+.2f}".replace("-", "−"), xpos(upper) + 3, annotation_y)
    label(pdf, "MBE", right - 47.2047, annotation_y)


def draw_figure(path, errors, offset):
    curves = {method: density(errors[method]) for method in METHODS[:2]}
    x, probability = curves["DRCT"]
    curves["Bias-corrected DRCT"] = (x + offset, probability)
    means = {method: error.mean() for method, error in errors.items()}

    left, right, gutter = 29, LAYOUT_WIDTH - 12, 20
    panel_width = (right - left - gutter) / 2
    pdf = canvas.Canvas(str(path), pagesize=(WIDTH, HEIGHT), pageCompression=1, invariant=1)
    pdf.setTitle("Figure 3: GHI error distributions relative to CAMS")
    pdf.scale(SCALE, SCALE)
    draw_panel(pdf, left, left + panel_width, "(a) Effect of super-resolution",
               METHODS[:2], "Super-resolution", curves, means, show_contraction=True)
    draw_panel(pdf, left + panel_width + gutter, right, "(b) Effect of additive bias correction",
               METHODS[1:], "Bias correction", curves, means)
    unit_label(pdf, [("GHI error relative to CAMS (W m", 8), ("−2", 6), (")", 8)],
               (left + right) / 2, 6)
    pdf.saveState()
    pdf.translate(11, (PLOT_TOP + PLOT_BOTTOM) / 2)
    pdf.rotate(90)
    unit_label(pdf, [("Probability density (10", 8), ("−3", 6), (" m", 8), ("2", 6),
                     (" W", 8), ("−1", 6), (")", 8)], 0, 0)
    pdf.restoreState()
    pdf.save()
    return means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True, help="Archive's native_daily_pairs directory")
    parser.add_argument("--additive-report", type=Path, required=True, help="Archived bias_experiment.json")
    parser.add_argument("--out", type=Path, required=True, help="Separate directory for the Figure 3 PDF and PNG")
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/times.ttf"),
                        help="Path to a regular Times New Roman TrueType font")
    args = parser.parse_args()

    font = TTFont(FONT, str(args.font))
    if font.face.name != b"TimesNewRomanPSMT":
        parser.error("--font must point to the regular Times New Roman font")
    pdfmetrics.registerFont(font)
    figure, preview = (args.out / name for name in ("figure3.pdf", "figure3_preview.png"))
    if figure.exists() or preview.exists():
        parser.error("Select an output directory without an existing Figure 3 PDF or PNG")
    report = json.loads(args.additive_report.read_text(encoding="utf-8"))
    errors, offset = load_errors(args.pairs, report)
    args.out.mkdir(parents=True, exist_ok=True)
    means = draw_figure(figure, errors, offset)
    with pdfium.PdfDocument(figure) as document:
        page = document[0]
        image = page.render(scale=DPI / 72).to_pil().convert("RGB")
        image.save(preview, dpi=(DPI, DPI))
    print(f"Plotted all {len(errors['DRCT']):,} common 2019 pairs with a fixed {offset:+.8f} W/m² correction.")
    print("MBE (W/m²): " + ", ".join(f"{method} {mean:+.2f}" for method, mean in means.items()))


if __name__ == "__main__":
    main()

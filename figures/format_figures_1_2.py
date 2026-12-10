"""Apply the manuscript's final sizes and lettering to the Figure 1 and 2 layouts."""

import argparse
from io import BytesIO
from math import atan2, degrees
from pathlib import Path

import pymupdf
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


WIDTH = 160 * mm
NORMAL, SCRIPT = 8, 6
# The Figure 2 crop and label locations are measured from the 180-dpi source proof.
PROOF_POINT = 72 / 180
FONTS = (
    ('Times', 'times.ttf', b'TimesNewRomanPSMT'),
    ('TimesBold', 'timesbd.ttf', b'TimesNewRomanPS-BoldMT'),
    ('TimesItalic', 'timesi.ttf', b'TimesNewRomanPS-ItalicMT'),
)


def spans(page):
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text('dict', flags=flags)['blocks']:
        for line in block['lines']:
            for span in line['spans']:
                yield line['dir'], span


def font_of(span):
    if 'Bold' in span['font']:
        return 'TimesBold'
    if 'Italic' in span['font']:
        return 'TimesItalic'
    return 'Times'


def ink(span):
    return colors.HexColor(f'#{span["color"]:06X}')


class Lettering:
    def __init__(self, pdf, scale, height):
        self.pdf = pdf
        self.scale = scale
        self.height = height

    def run(self, x, y, parts, *, angle=0, align='left', color=colors.black):
        lengths = [pdfmetrics.stringWidth(text, font, size) for text, font, size, _ in parts]
        width = sum(lengths)
        offset = {'left': 0, 'center': -width / 2, 'right': -width}[align]
        self.pdf.saveState()
        self.pdf.translate(x * self.scale, self.height - y * self.scale)
        self.pdf.rotate(angle)
        self.pdf.setFillColor(color)
        for (text, font, size, rise), length in zip(parts, lengths, strict=True):
            self.pdf.setFont(font, size)
            self.pdf.drawString(offset, rise, text)
            offset += length
        self.pdf.restoreState()

    def label(self, text, x, y, *, font='Times', **kwargs):
        self.run(x, y, [(text, font, NORMAL, 0)], **kwargs)

    def superscript(self, parts, x, y, **kwargs):
        self.run(x, y, [(text, 'Times', SCRIPT if small else NORMAL, 3 if small else 0)
                        for text, small in parts], **kwargs)


def architecture(page, letter):
    source = list(spans(page))
    i = 0
    while i < len(source):
        direction, span = source[i]
        x, y = span['origin']
        text = span['text']
        font = font_of(span)
        width = pdfmetrics.stringWidth(text, font, span['size'])
        parts = [(text, font, NORMAL, 0)]
        if i + 1 < len(source) and source[i + 1][1]['size'] < 7:
            i += 1
            subscript = source[i][1]
            width += pdfmetrics.stringWidth(subscript['text'], font_of(subscript), subscript['size'])
            parts.append((subscript['text'], font_of(subscript), SCRIPT, -1.3))
        angle = degrees(atan2(-direction[1], direction[0]))
        if text in ('W-MSA / SW-MSA: (Shifted) window-based', 'multi-head self-attention',
                    'MLP: Multi-layer perceptron'):
            letter.run(x - 1.5, y, parts, color=ink(span))
        elif text in ('(a)', '(b)', 'Dense connection', 'Residual connection'):
            letter.run(x, y, parts, color=ink(span))
        elif x > 386 and y < 32:
            letter.run(x + width, y, parts, align='right', color=ink(span))
        else:
            letter.run(x + direction[0] * width / 2, y + direction[1] * width / 2,
                       parts, angle=angle, align='center', color=ink(span))
        i += 1


def reconstruction(letter):
    point = PROOF_POINT

    def bar(x0, y0, x1, y1):
        factor = point * letter.scale
        letter.pdf.setFillColor(colors.black)
        letter.pdf.rect(x0 * factor, letter.height - y1 * factor,
                        (x1 - x0) * factor, (y1 - y0) * factor, fill=1, stroke=0)

    def mark(x0, y0, x1, y1):
        factor = point * letter.scale
        letter.pdf.setStrokeColor(colors.black)
        letter.pdf.setLineWidth(.55)
        letter.pdf.line(x0 * factor, letter.height - y0 * factor,
                        x1 * factor, letter.height - y1 * factor)

    def label(text, x, y, **kwargs):
        letter.label(text, x * point, y * point, **kwargs)

    def irradiance(text, x, y, **kwargs):
        letter.superscript([(text + ' [W/m', False), ('2', True), (']', False)],
                           x * point, y * point, align='center', **kwargs)

    for tag, method, left in [('(a)', 'Bicubic', 68), ('(b)', 'DRCT', 519)]:
        center = left + 173
        bar(left - .2, 3, left + 346, 26.5)
        label(tag, left - 28, 14.6)
        label(f'{method}: 4 km to 1 km', center, 20.5, align='center', color=colors.white)
        for tick, fraction in zip(('0', '400', '800', '1200'), (0, 1 / 3, 2 / 3, 1), strict=True):
            x = left + fraction * 346
            y = 372 - fraction * 346
            label(tick, x, 394, align='center')
            label(tick, left - 10, y + 5.2, align='right')
            mark(x, 372, x, 379)
            mark(left - 6, y, left, y)
        irradiance('FY-3C Observation', center, 417)
        irradiance(f'{method} Result', left - 50, 199, angle=90)

    bar(5, 437, 851, 457.2)
    bar(850.6, 457, 880.8, 795.8)
    label('(c)', 5, 432.5)
    for column in range(10):
        label(f'Sample {column + 1}', 5 + (column + .5) * 84.6, 452.6,
              align='center', color=colors.white)
    for row, method in enumerate(('FY-4A', 'Bicubic', 'DRCT', 'FY-3C')):
        label(method, 861, 457 + (row + .5) * 84.6,
              angle=-90, align='center', color=colors.white)
    label('Clear-sky index (CSI)', 355, 826, align='right')
    for i, text in enumerate(('0.00', '0.27', '0.47', '0.59', '0.79', '2.00')):
        x = 370 + i * 62.4
        mark(x, 828.7, x, 832)
        label(text, x, 846, align='center')


def reconstruction_graphics(original, height, scale):
    # The visible lettering in the source was converted to paths. Clip to
    # the scientific panels and retain their embedded images and vector paths.
    areas = ((67.4, 26.25, 414.6, 372.65), (518.4, 26.25, 865.6, 372.65),
             (4.6, 456.95, 850.95, 796.05), (368.7, 812.7, 683.1, 829.15))
    with pymupdf.open() as graphics:
        target = graphics.new_page(width=WIDTH, height=height)
        for bounds in areas:
            clip = pymupdf.Rect(*(value * PROOF_POINT for value in bounds))
            target.show_pdf_page(clip * scale, original, 0, clip=clip)
        return BytesIO(graphics.tobytes(garbage=4, deflate=True))


def resize(index, source, destination):
    with pymupdf.open(source) as original:
        if len(original) != 1:
            raise ValueError(f'Expected a single-page layout: {source}')
        page = original[0]
        source_width, source_height = ((180, 130.712) if index == 1 else (125, 120.976))
        if (abs(page.rect.width / mm - source_width) > .02
                or abs(page.rect.height / mm - source_height) > .02):
            raise ValueError(f'Unexpected dimensions of the Figure {index} input layout: {source}')
        scale = WIDTH / page.rect.width
        height = page.rect.height * scale
        overlay = BytesIO()
        pdf = canvas.Canvas(overlay, pagesize=(WIDTH, height), pageCompression=1, invariant=1)
        lettering = Lettering(pdf, scale, height)
        if index == 1:
            architecture(page, lettering)
        else:
            reconstruction(lettering)
        pdf.save()

    graphics_pdf = PdfWriter(clone_from=source)
    graphics_pdf.remove_text()
    graphics = BytesIO()
    graphics_pdf.write(graphics)
    if index == 2:
        with pymupdf.open(stream=graphics.getvalue()) as stripped:
            graphics = reconstruction_graphics(stripped, height, scale)

    writer = PdfWriter()
    target = writer.add_blank_page(WIDTH, height)
    if index == 1:
        target.merge_transformed_page(PdfReader(graphics).pages[0], Transformation().scale(scale))
    else:
        target.merge_page(PdfReader(graphics).pages[0])
    target.merge_page(PdfReader(overlay).pages[0])
    writer.compress_identical_objects(remove_duplicates=True, remove_unreferenced=True)
    writer.add_metadata({'/Title': f'Figure {index}'})
    writer.write(destination)
    print(f'{destination}: {WIDTH / mm:.3f} × {height / mm:.3f} mm')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure1', type=Path, required=True, help='180-mm DRCT architecture layout PDF')
    parser.add_argument('--figure2', type=Path, required=True, help='125-mm combined FY-3C scatter and CSI layout PDF')
    parser.add_argument('--out', type=Path, required=True, help='Separate output directory')
    parser.add_argument('--font-dir', type=Path, default=Path('C:/Windows/Fonts'),
                        help='Directory containing Times New Roman regular, bold and italic fonts')
    args = parser.parse_args()
    destinations = [args.out / f'figure{index}.pdf' for index in (1, 2)]
    if any(path.exists() for path in destinations):
        parser.error('Select an output directory without existing Figure 1 or 2 PDFs')
    for name, filename, expected in FONTS:
        font = TTFont(name, str(args.font_dir / filename))
        if font.face.name != expected:
            parser.error(f'{filename} must be the corresponding Times New Roman font')
        pdfmetrics.registerFont(font)
    args.out.mkdir(parents=True, exist_ok=True)
    for index, (source, destination) in enumerate(zip((args.figure1, args.figure2), destinations, strict=True), 1):
        resize(index, source, destination)


if __name__ == '__main__':
    main()

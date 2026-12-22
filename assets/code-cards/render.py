"""Render code cards (i.e., SVG images of highlighted Rust code and its printed output), from plain text sources."""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template.svg"
LOGO = HERE.parent / "logos" / "ryft.svg"

# Layout in CSS pixels. The colors and fonts live in the template.
WIDTH = 1400
MARGIN = 55
CARD_WIDTH = WIDTH - 2 * MARGIN
BAR_HEIGHT = 94
LOGO_X, LOGO_Y, LOGO_HEIGHT = 34, 18, 62
TITLE_SIZE = 22
TEXT_X = 40
LINE_HEIGHT = 1.5
CODE_PADDING = (28, 30)
OUTPUT_PADDING = (14, 26)
LABEL_SIZE, LABEL_HEIGHT = 17, 34
FOOTER_SIZE, FOOTER_HEIGHT = 21, 59
MAX_FONT_SIZE = 26
# Monospaced fonts advance by 0.60 to 0.62 em per character. The widest one decides whether a line fits.
ADVANCE = 0.62

KEYWORDS = {"as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "fn", "for", "if",
            "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return", "self", "static",
            "struct", "super", "trait", "type", "unsafe", "use", "where", "while"}
TOKEN = re.compile(r"""
    (?P<comment>//[^\n]*)
  | (?P<string>"(?:[^"\\]|\\.)*")
  | (?P<number>(?:(?<![\w)\]])-)?\b\d+(?:\.\d+)?(?:f32|f64|[iu](?:8|16|32|64|size))?\b)
  | (?P<macro>\b[a-z_][a-z0-9_]*!)
  | (?P<definition>(?<=\bfn\s)[a-z_][a-z0-9_]*)
  | (?P<call>\b[a-z_][a-z0-9_]*(?=\s*(?:::<[^()]*>)?\())
  | (?P<type>\b(?:[A-Z][A-Za-z0-9]*|f32|f64|[iu](?:8|16|32|64|size)|bool|str)\b)
  | (?P<word>\b[a-z_][a-z0-9_]*\b)
""", re.X)
ATTRIBUTE = re.compile(r"#!?\[[a-z_][a-z0-9_:]*(\()?")
KEY = re.compile(r"\b[a-z_][a-z0-9_]*(?=\s*=[^=])")


def highlight_code(code):
    """Yield `(kind, text)` pairs for Rust code without attributes. The kind is `None` for plain text."""
    position = 0
    for match in TOKEN.finditer(code):
        if match.start() > position:
            yield None, code[position:match.start()]
        kind, text = match.lastgroup, match.group()
        if kind in ("word", "call") and text in KEYWORDS:
            kind = "keyword"
        elif kind == "word":
            kind = None
        elif kind == "definition":
            kind = "call"
        yield kind, text
        position = match.end()
    if position < len(code):
        yield None, code[position:]


def highlight_attribute(attribute):
    """Yield the pairs of one whole attribute. A name before `=` is a key and each value is ordinary code."""
    match = ATTRIBUTE.match(attribute)
    if match is None or match.group(1) is None or not attribute.endswith(")]"):
        yield "attribute", attribute
        return
    yield "attribute", attribute[:match.end()]
    arguments, position = attribute[match.end():-2], 0
    for key in KEY.finditer(arguments):
        yield from highlight_code(arguments[position:key.start()])
        yield "key", key.group()
        position = key.end()
    yield from highlight_code(arguments[position:])
    yield "attribute", attribute[-2:]


def highlight(code):
    """Return `(kind, text)` pairs for Rust code with neighbors of the same kind joined."""
    pairs = []
    for kind, text in highlight_items(code):
        if pairs and pairs[-1][0] == kind:
            pairs[-1] = (kind, pairs[-1][1] + text)
        else:
            pairs.append((kind, text))
    return pairs


def highlight_items(code):
    """Yield `(kind, text)` pairs for Rust code. An attribute runs from `#[` to its matching bracket."""
    position = 0
    while True:
        opening = re.compile(r"#!?\[").search(code, position)
        if opening is None:
            break
        start, depth, end = opening.start(), 0, opening.end() - 1
        while end < len(code):
            depth += {"[": 1, "]": -1}.get(code[end], 0)
            if depth == 0:
                break
            end += 1
        yield from highlight_code(code[position:start])
        yield from highlight_attribute(code[start:end + 1])
        position = end + 1
    yield from highlight_code(code[position:])


def lines(pairs):
    """Split highlighted pairs into one list of pairs per line because SVG text does not wrap."""
    result = [[]]
    for kind, text in pairs:
        for index, part in enumerate(text.split("\n")):
            if index > 0:
                result.append([])
            if part:
                result[-1].append((kind, part))
    return result


def parse(source):
    """Parse a card source into its fields and its `(kind, body)` sections."""
    header, *sections = re.split(r"^=====[ \t]*(\S.*?)[ \t]*$\n?", source, flags=re.M)
    fields = {}
    for line in header.splitlines():
        if line.strip():
            name, separator, value = line.partition(":")
            if not separator:
                raise ValueError(f"expected `name: value` before the first section but found {line!r}")
            fields[name.strip()] = value.strip()
    unknown = set(fields) - {"title", "footer", "font-size"}
    if unknown:
        raise ValueError(f"unknown fields {sorted(unknown)}")
    sections = [(kind, body.strip("\n")) for kind, body in zip(sections[::2], sections[1::2])]
    if not sections:
        raise ValueError("a card needs at least one section such as `===== rust`")
    return fields, sections


def logo():
    """Return the wordmark as a nested SVG in the colors of its dark theme, which the card always uses."""
    source = LOGO.read_text()
    view_box = re.search(r'viewBox="([^"]+)"', source).group(1)
    _, _, width, height = map(float, view_box.split())
    for name, light, dark in re.findall(r'\[([a-z-]+)="(#\w+)"\]\s*\{\s*[a-z-]+:\s*(#\w+);', source):
        source = source.replace(f'{name}="{light}"', f'{name}="{dark}"')
    inner = source[source.index("</style>") + len("</style>"):source.rindex("</svg>")].strip()
    size = f'width="{LOGO_HEIGHT * width / height:.2f}" height="{LOGO_HEIGHT}"'
    return f'    <svg x="{LOGO_X}" y="{LOGO_Y}" {size} viewBox="{view_box}">\n{inner}\n    </svg>'


def render(source):
    """Render a card source to an SVG document. Return the document with its width and height."""
    fields, sections = parse(source)
    longest = max(len(line) for _, body in sections for line in body.split("\n"))
    available = CARD_WIDTH - 2 * TEXT_X
    font_size = min(int(fields.get("font-size", MAX_FONT_SIZE)), int(available / (max(longest, 1) * ADVANCE)))
    line_height = LINE_HEIGHT * font_size

    def text(css_class, x, y, content):
        return f'    <text class="{css_class}" x="{x}" y="{y:.1f}" xml:space="preserve">{content}</text>'

    def rule(y):
        return f'    <line class="rule" x1="0" y1="{y:.1f}" x2="{CARD_WIDTH}" y2="{y:.1f}"/>'

    elements, y = [rule(BAR_HEIGHT + 0.5)], BAR_HEIGHT + 1
    for index, (kind, body) in enumerate(sections):
        if index > 0:
            elements.append(rule(y + 0.5))
            y += 1
        if kind == "rust":
            css_class, rows, (top, bottom) = "code", lines(highlight(body)), CODE_PADDING
            y += top
        else:
            css_class, rows, (top, bottom) = "output", lines([(None, body)]), OUTPUT_PADDING
            height = top + LABEL_HEIGHT + len(rows) * line_height + bottom
            panel = f'    <rect class="output-panel" y="{y:.1f}" width="{CARD_WIDTH}" height="{height:.1f}"/>'
            elements.append(panel)
            elements.append(text("label", TEXT_X, y + top + 20, escape(kind.upper())))
            y += top + LABEL_HEIGHT
        for row in rows:
            content = "".join(f'<tspan class="{kind}">{escape(part)}</tspan>' if kind else escape(part)
                              for kind, part in row)
            if content:
                elements.append(text(css_class, TEXT_X, y + 0.5 * line_height + 0.34 * font_size, content))
            y += line_height
        y += bottom

    footer = ""
    if fields.get("footer"):
        footer = "\n".join([rule(y + 0.5), text("footer", TEXT_X, y + 36.5, escape(fields["footer"]))])
        y += FOOTER_HEIGHT

    height = round(y) + 2 * MARGIN
    values = {
        "width": WIDTH, "height": height, "card_x": MARGIN, "card_y": MARGIN, "card_width": CARD_WIDTH,
        "card_height": round(y), "font_size": font_size, "title": escape(fields.get("title", "")),
        "title_x": CARD_WIDTH - LOGO_X, "title_y": f"{LOGO_Y + LOGO_HEIGHT / 2 + 0.35 * TITLE_SIZE:.1f}",
        "logo": logo(), "sections": "\n".join(elements), "footer": footer,
    }
    document = re.sub(r"\{\{(\w+)\}\}", lambda match: str(values[match.group(1)]), TEMPLATE.read_text())
    return document, WIDTH, height


def browser():
    """Find a Chromium browser to rasterize with. The `CHROME` environment variable overrides the search."""
    candidates = [os.environ.get("CHROME"), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                  shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser")]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit("no Chromium browser found, so set CHROME to the path of one")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path, help="card sources, each rendered to an SVG file beside it")
    parser.add_argument("--png", action="store_true", help="also write a PNG at twice the size, which needs Chrome")
    arguments = parser.parse_args()
    for source in arguments.sources:
        try:
            document, width, height = render(source.read_text())
        except ValueError as error:
            raise SystemExit(f"{source}: {error}")
        output = source.with_suffix(".svg")
        output.write_text(document)
        print(f"{output} ({width}x{height})")
        if arguments.png:
            image = source.with_suffix(".png").resolve()
            subprocess.run([browser(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                            "--force-device-scale-factor=2", f"--window-size={width},{height}",
                            f"--screenshot={image}", output.resolve().as_uri()],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"{image.relative_to(Path.cwd()) if image.is_relative_to(Path.cwd()) else image}")


if __name__ == "__main__":
    sys.exit(main())

"""Checks of the card source parser, the Rust highlighter and the rendered SVG."""

import unittest
import xml.etree.ElementTree as ElementTree

from render import highlight, lines, parse, render


class RenderTests(unittest.TestCase):
    def test_parse(self):
        fields, sections = parse("title: A\nfooter: B: C\n\n===== rust\nlet x = 1;\n\nlet y = 2;\n===== prints\n3\n")
        self.assertEqual(fields, {"title": "A", "footer": "B: C"})
        self.assertEqual(sections, [("rust", "let x = 1;\n\nlet y = 2;"), ("prints", "3")])
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            parse("subtitle: A\n===== rust\nx\n")
        with self.assertRaisesRegex(ValueError, "at least one section"):
            parse("title: A\n")

    def test_highlight(self):
        self.assertEqual(
            list(highlight("fn energy(samples: &Array) -> f32 { samples.sum(-2.0f32 - 1) }")),
            [("keyword", "fn"), (None, " "), ("call", "energy"), (None, "(samples: &"), ("type", "Array"),
             (None, ") -> "), ("type", "f32"), (None, " { samples."), ("call", "sum"), (None, "("),
             ("number", "-2.0f32"), (None, " - "), ("number", "1"), (None, ") }")],
        )
        self.assertEqual(
            list(highlight('// Print it.\nprintln!("{x}");')),
            [("comment", "// Print it."), (None, "\n"), ("macro", "println!"), (None, "("), ("string", '"{x}"'),
             (None, ");")],
        )

    def test_highlight_attributes(self):
        self.assertEqual(list(highlight("#[kernel]\nfn f() {}"))[0], ("attribute", "#[kernel]"))
        self.assertEqual(
            list(highlight("#[output(\n    data_type = F32,\n    tile = [2]\n)] x")),
            [("attribute", "#[output("), (None, "\n    "), ("key", "data_type"), (None, " = "), ("type", "F32"),
             (None, ",\n    "), ("key", "tile"), (None, " = ["), ("number", "2"), (None, "]\n"), ("attribute", ")]"),
             (None, " x")],
        )

    def test_lines(self):
        self.assertEqual(lines([("attribute", "#[a(\n)]"), (None, "\n\nx")]),
                         [[("attribute", "#[a(")], [("attribute", ")]")], [], [(None, "x")]])

    def test_render(self):
        source = "title: A < B\nfooter: C & D\n\n===== rust\nlet x = 1;\n\nlet y = x;\n===== prints\n1 < 2\n"
        document, width, height = render(source)
        root = ElementTree.fromstring(document)
        self.assertEqual((root.get("width"), root.get("height")), (str(width), str(height)))
        namespace = "{http://www.w3.org/2000/svg}"
        texts = {css_class: ["".join(text.itertext()) for text in root.iter(f"{namespace}text")
                             if text.get("class") == css_class]
                 for css_class in ("title", "code", "label", "output", "footer")}
        self.assertEqual(texts, {"title": ["A < B"], "code": ["let x = 1;", "let y = x;"], "label": ["PRINTS"],
                                 "output": ["1 < 2"], "footer": ["C & D"]})
        self.assertNotIn("{{", document)

        # A long line shrinks the font so that the line still fits in the card.
        wide, _, _ = render("===== rust\n" + "x" * 120 + "\n")
        self.assertIn("font-size: 16px;", wide)
        self.assertIn("font-size: 26px;", document)


if __name__ == "__main__":
    unittest.main()

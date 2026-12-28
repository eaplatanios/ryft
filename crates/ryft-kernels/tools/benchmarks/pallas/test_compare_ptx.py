"""Check paired PTX inspection offline, including the source locations of inline transfers and waits."""

import hashlib
import tempfile
import unittest

from pathlib import Path

import compare_ptx


HEADER = ".version 9.4\n.target sm_100a\n.address_size 64\n"


class PtxTest(unittest.TestCase):
    def test_read_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pair.ptx"
            data = (HEADER + """\
.visible .entry other() { ret; }
.visible .entry main()
.maxntid 128, 1, 1
{
    .reg .pred p;
    // Ignore the closing brace } and the text ret;
    .loc 1 1 0
    { wait: @!p bra.uni wait; }
    ld.shared.v2.b32
        {%r1, %r2}, [%rd1];
    /* { */ @%p2 ld.shared.v2.b32 {%r3, %r4}, [%rd2];
    prototype_0 : .callprototype ()_ (.param .b64 _);
    call (), %rd3, (param0), prototype_0;
    bar.sync 0; ret;
$L__func_end0:
}
""").replace("\n", "\r\n").encode()
            path.write_bytes(data)
            log = path.with_suffix(".ptxas")
            log.write_text("ptxas info : Used 48 registers\n")

            info, instructions = compare_ptx.read_entry(path, "main")

            self.assertEqual(info["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual((info["target"], info["version"]), ("sm_100a", "9.4"))
            self.assertEqual(info["directives"], [".maxntid 128, 1, 1"])
            self.assertEqual(info["lines"], [5, 19])
            self.assertEqual(info["module_ptxas"]["sha256"], hashlib.sha256(log.read_bytes()).hexdigest())
            self.assertEqual(info["module_ptxas"]["resources"], ["ptxas info : Used 48 registers"])
            self.assertEqual(instructions, {
                "bra.uni": dict(count=1, predicated=1, first_line=11),
                "ld.shared.v2.b32": dict(count=2, predicated=1, first_line=12),
                "call": dict(count=1, predicated=0, first_line=16),
                "bar.sync": dict(count=1, predicated=0, first_line=17),
                "ret": dict(count=1, predicated=0, first_line=17),
            })

    def test_read_entry_requires_one_complete_definition(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "module.ptx"
            path.write_text(HEADER + ".entry a() { ret; }\n.entry b() { ret; }\n")
            for name in (None, "missing"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "one matching entry"):
                    compare_ptx.read_entry(path, name)

            for text in ("", ".entry a() {", ".entry a() { ret }", ".entry a() { .reg .pred p; }"):
                path.write_text(HEADER + text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    compare_ptx.read_entry(path)

            path.write_text(HEADER + ".entry a() { $dot\nbar.sync 0; ret; }")
            with self.assertRaisesRegex(ValueError, "unrecognized PTX statement"):
                compare_ptx.read_entry(path)

    def test_compare(self):
        with tempfile.TemporaryDirectory() as directory:
            pallas = Path(directory) / "pallas.ptx"
            ryft = Path(directory) / "ryft.ptx"
            pallas.write_text(HEADER + ".entry a() { ld.shared::cta.b32 %r1, [%rd1]; ret; }")
            ryft.write_text(HEADER + ".entry b() { ld.shared::cluster.b32 %r1, [%rd1]; ret; }")

            result = compare_ptx.compare(pallas, ryft)

            self.assertEqual((result["pallas"]["entry"], result["ryft"]["entry"]), ("a", "b"))
            self.assertNotIn("module_ptxas", result["ryft"])
            stats = result["static_instructions"]
            self.assertIsNone(stats["ld.shared::cta.b32"]["ryft"])
            self.assertIsNone(stats["ld.shared::cluster.b32"]["pallas"])
            self.assertEqual(stats["ret"]["pallas"], stats["ret"]["ryft"])


if __name__ == "__main__":
    unittest.main()

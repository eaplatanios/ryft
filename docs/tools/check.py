#!/usr/bin/env python3
"""Builds and checks the Ryft guide prototype. See `USAGE.md` beside this file for the commands.

The unit of verification is the program a reader copies. Each case in `docs/examples/cases.toml` names the source
regions that make up one program and the dependency entries the guide advertises for it. This script assembles the
program, compares it with what the built book delivers, and runs it in a fresh Cargo project that has an empty
`[workspace]` and no dependencies beyond the advertised ones.
"""

import argparse
import functools
import html.parser
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import urllib.parse
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent
ROOT = DOCS.parent
EXAMPLES = DOCS / "examples"
SOURCES = DOCS / "src"
LOGOS = ROOT / "assets" / "logos"

# One contributor setup. `check.py tools` compares the installed versions with these pins.
TOOLS = {"mdbook": "0.5.4", "mdbook-katex": "0.10.0"}
REPOSITORY = "https://github.com/eaplatanios/ryft"

# The locked build of mdbook-katex 0.10.0 compiles against the mdBook 0.5.3 libraries and warns about any other
# patch release. The two agree on the preprocessor interface. Every other warning fails the build.
KNOWN_WARNINGS = ("This mdbook-katex was built against mdbook v0.5.3, but we are being called from mdbook v0.5.4",)
SITE_PREFIX = "ryft"

# A reference consumer must never pull in the native XLA stack. Cargo unifies features within one build, so a
# workspace build cannot show this.
NATIVE_PACKAGES = ("ryft-xla-sys", "ryft-xla", "ryft-mlir", "ryft-pjrt")

# mdBook's content column is 750 pixels wide and shows 86 columns of code. Guide programs are formatted to 80 columns,
# which leaves room for the copy button. Nothing else that a page shows in a code block may pass 86, because the
# block would then scroll sideways. Program output is the one exception, since the program decides its width.
CODE_WIDTH = 80
COLUMN_WIDTH = 86

# The shared `backend` key. Every page that offers both backends has one heading with each of these anchors.
BACKEND_ANCHORS = {"reference": "reference", "xla": "xla"}

# The whole body of a chapter that is planned and not written yet. `SUMMARY.md` lists such a chapter so that the
# sidebar shows the planned structure.
PLACEHOLDER = "TODO(eaplatanios): Write this."

ANCHOR = re.compile(r"^\s*// ANCHOR: ([\w-]+)\s*$")
ANCHOR_END = re.compile(r"^\s*// ANCHOR_END: ([\w-]+)\s*$")
INCLUDE = re.compile(r"\{\{\s*#include\s+([^\s}:]+)(?::([\w-]+))?\s*\}\}")


class CheckFailure(Exception):
    """A check found a defect in the guide, an example or the environment."""


def fail(message):
    raise CheckFailure(message)


# ---------------------------------------------------------------------------------------------------------------------
# Running commands and measuring them
# ---------------------------------------------------------------------------------------------------------------------


def process_tree_rss(root_pid):
    """Returns the summed resident memory in bytes of `root_pid` and all of its descendants."""
    listing = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    children, rss = {}, {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) == 3:
            pid, parent, kilobytes = (int(field) for field in fields)
            children.setdefault(parent, []).append(pid)
            rss[pid] = kilobytes * 1024
    total, pending = 0, [root_pid]
    while pending:
        pid = pending.pop()
        total += rss.get(pid, 0)
        pending.extend(children.get(pid, []))
    return total


def run(command, *, cwd=None, env=None, timeout=600, measurements=None, label=None):
    """Runs `command` and returns `(exit code, stdout, stderr)`. The timeout applies to this command alone.

    When `measurements` is a list, this appends the wall time and the peak resident memory summed over the whole
    process tree, sampled four times per second. The sum matters because Cargo runs several compilers at once.
    """
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak = [0]
    finished = threading.Event()

    def sample():
        while not finished.wait(0.25):
            peak[0] = max(peak[0], process_tree_rss(process.pid))

    sampler = threading.Thread(target=sample, daemon=True)
    if measurements is not None:
        sampler.start()
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        fail(f"`{' '.join(map(str, command))}` exceeded its {timeout}-second timeout")
    finally:
        finished.set()
    if measurements is not None:
        measurements.append(
            {
                "label": label or " ".join(map(str, command[:3])),
                "seconds": round(time.monotonic() - started, 2),
                "peak_tree_rss_bytes": peak[0],
                "exit_code": process.returncode,
            }
        )
    return process.returncode, stdout, stderr


def directory_bytes(path):
    """Returns `(sum of file sizes, bytes allocated on disk)` for everything under `path`."""
    apparent = allocated = 0
    for directory, _, files in os.walk(path):
        for name in files:
            status = os.lstat(os.path.join(directory, name))
            apparent += status.st_size
            allocated += status.st_blocks * 512
    return apparent, allocated


# ---------------------------------------------------------------------------------------------------------------------
# The case inventory and source regions
# ---------------------------------------------------------------------------------------------------------------------


@functools.cache
def regions(path):
    """Returns the named regions of an example source as lists of lines, with all region markers removed."""
    opened, closed = {}, {}
    for line in path.read_text().splitlines():
        if match := ANCHOR.match(line):
            name = match.group(1)
            if name in opened or name in closed:
                fail(f"{path.relative_to(ROOT)}: region `{name}` starts more than once")
            opened[name] = []
        elif match := ANCHOR_END.match(line):
            name = match.group(1)
            if name not in opened:
                fail(f"{path.relative_to(ROOT)}: region `{name}` ends without a matching start")
            closed[name] = opened.pop(name)
        else:
            for lines in opened.values():
                lines.append(line)
    if opened:
        fail(f"{path.relative_to(ROOT)}: region `{next(iter(opened))}` never ends")
    return closed


def region(reference, context):
    """Resolves `path:name` under `docs/examples` to the text of one region."""
    path_text, _, name = reference.partition(":")
    path = EXAMPLES / path_text
    if not path.is_file():
        fail(f"{context}: `{path_text}` does not exist under docs/examples")
    if not name:
        fail(f"{context}: `{reference}` must name a region, because a whole Rust file carries its region markers")
    found = regions(path)
    if name not in found:
        fail(f"{context}: `{path_text}` has no region `{name}` (it has {', '.join(sorted(found)) or 'none'})")
    return "\n".join(found[name])


def load_cases(selected=None):
    """Reads and validates `cases.toml`. Returns `(cases, dependency sets)`."""
    inventory = tomllib.loads((EXAMPLES / "cases.toml").read_text())
    dependency_sets = inventory.get("dependency-sets", {})
    cases, seen = [], set()
    for case in inventory.get("cases", []):
        identifier = case.get("id", "<missing id>")
        context = f"case `{identifier}`"
        if identifier in seen:
            fail(f"{context}: duplicate identifier")
        seen.add(identifier)
        for key in ("sources", "dependencies", "group", "check", "shown-in"):
            if key not in case:
                fail(f"{context}: missing `{key}`")
        if case["dependencies"] not in dependency_sets:
            fail(f"{context}: unknown dependency set `{case['dependencies']}`")
        if case["group"] not in ("host", "xla-cpu"):
            fail(f"{context}: `group` must be `host` or `xla-cpu`")
        if case["check"] not in ("run", "check-only"):
            fail(f"{context}: `check` must be `run` or `check-only`")
        case.setdefault("excerpted-in", [])
        if not case["shown-in"] and not case["excerpted-in"]:
            fail(f"{context}: no chapter shows this case, so nobody can copy what it checks")
        for chapter in case["shown-in"] + case["excerpted-in"]:
            if not (SOURCES / chapter).is_file():
                fail(f"{context}: `{chapter}` is not a chapter under docs/src")
        if "expected-output" in case and not (EXAMPLES / case["expected-output"]).is_file():
            fail(f"{context}: expected output `{case['expected-output']}` does not exist")
        case["program"] = ""
        for index, source in enumerate(case["sources"]):
            # Adjacent import regions form one group, as rustfmt expects. Everything else is a separate item.
            grouped = index > 0 and source.endswith(":imports") and case["sources"][index - 1].endswith(":imports")
            case["program"] += ("" if index == 0 else "\n" if grouped else "\n\n") + region(source, context)
        case["program"] += "\n"
        case["excerpt"] = region(case["sources"][-1], context)
        mains = len(re.findall(r"^fn main\(", case["program"], flags=re.MULTILINE))
        if mains != 1:
            fail(f"{context}: the assembled program has {mains} `main` functions and needs exactly one")
        cases.append(case)
    if selected:
        cases = [case for case in cases if case["id"] in selected]
        if missing := set(selected) - {case["id"] for case in cases}:
            fail(f"no case named {', '.join(sorted(missing))}")
    return cases, dependency_sets


def check_region_use(cases):
    """Rejects regions that no case and no chapter uses, because a stale region is code nobody checks."""
    used = {tuple(source.partition(":")[::2]) for case in cases for source in case["sources"]}
    for chapter, path_text, name in chapter_includes():
        if name and not path_text.startswith("generated/"):
            used.add((path_text, name))
    for path in sorted(EXAMPLES.rglob("*.rs")):
        relative = str(path.relative_to(EXAMPLES))
        for name in regions(path):
            if (relative, name) not in used:
                fail(f"docs/examples/{relative}: region `{name}` is not used by any case or chapter")


@functools.cache
def workspace_packages():
    """Maps each workspace package to its directory, as Cargo reports it."""
    code, stdout, stderr = run(["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], cwd=ROOT)
    if code != 0:
        fail(f"`cargo metadata` failed:\n{stderr}")
    return {package["name"]: Path(package["manifest_path"]).parent for package in json.loads(stdout)["packages"]}


def dependency_entries(dependencies, source):
    """Renders the `[dependencies]` tables of a dependency set. `source` maps a package to its source lines."""
    tables = []
    for package, options in dependencies.items():
        lines = [f"[dependencies.{package}]", *source(package)]
        if options.get("default-features") is False:
            lines.append("default-features = false")
        if features := options.get("features"):
            lines.append("features = [" + ", ".join(f'"{feature}"' for feature in features) + "]")
        if unknown := set(options) - {"default-features", "features"}:
            fail(f"dependency `{package}` has unsupported keys {sorted(unknown)}")
        tables.append("\n".join(lines))
    return "\n\n".join(tables) + "\n"


@functools.cache
def revision():
    code, stdout, stderr = run(["git", "rev-parse", "HEAD"], cwd=ROOT)
    if code != 0:
        fail(f"`git rev-parse HEAD` failed:\n{stderr}")
    return stdout.strip()


def displayed_dependencies(dependencies):
    """The entries the development guide shows. Every Ryft crate is pinned to the same full revision."""
    return dependency_entries(dependencies, lambda _: [f'git = "{REPOSITORY}"', f'rev = "{revision()}"'])


# ---------------------------------------------------------------------------------------------------------------------
# Chapters and include fragments
# ---------------------------------------------------------------------------------------------------------------------


def chapters():
    """Returns the chapter paths listed in `SUMMARY.md`, relative to `docs/src`."""
    listed = re.findall(r"\]\(([^)#]+\.md)\)", (SOURCES / "SUMMARY.md").read_text())
    for chapter in listed:
        if not (SOURCES / chapter).is_file():
            fail(f"SUMMARY.md lists `{chapter}`, which does not exist")
    return listed


def check_placeholders(arguments):
    """Reports the planned chapters that are not written yet, and fails on them when the site is to be published."""
    unwritten = [chapter for chapter in chapters() if PLACEHOLDER in (SOURCES / chapter).read_text()]
    if unwritten and arguments.reject_placeholders:
        fail(f"{len(unwritten)} chapters are placeholders and must not be published: {', '.join(unwritten)}")
    if unwritten:
        print(f"  --  {len(unwritten)} of {len(chapters())} chapters are placeholders")


def chapter_includes():
    """Yields `(chapter, path relative to docs/examples or generated/, region)` for every include directive."""
    for chapter in chapters():
        chapter_path = SOURCES / chapter
        for match in INCLUDE.finditer(chapter_path.read_text()):
            target = (chapter_path.parent / match.group(1)).resolve()
            if target.is_relative_to(DOCS / "generated"):
                yield chapter, "generated/" + str(target.relative_to(DOCS / "generated")), match.group(2)
            elif target.is_relative_to(EXAMPLES):
                yield chapter, str(target.relative_to(EXAMPLES)), match.group(2)
            else:
                fail(f"{chapter}: include `{match.group(1)}` must point into docs/examples or docs/generated")


def check_includes(cases):
    """Checks every include fragment against the sources before mdBook runs.

    mdBook logs a missing file and renders a missing region as an empty block, and its build still succeeds. This
    check turns both into failures.
    """
    identifiers = {case["id"] for case in cases}
    for chapter, path_text, name in chapter_includes():
        context = f"docs/src/{chapter}"
        if path_text.startswith("generated/"):
            identifier = Path(path_text).stem
            if identifier not in identifiers:
                fail(f"{context}: include of `{path_text}` names no case in cases.toml")
        elif path_text.endswith(".rs"):
            region(f"{path_text}:{name or ''}", context)
        elif not (EXAMPLES / path_text).is_file():
            fail(f"{context}: included file `{path_text}` does not exist under docs/examples")


# ---------------------------------------------------------------------------------------------------------------------
# Consumer projects
# ---------------------------------------------------------------------------------------------------------------------


def toolchain_environment():
    """Pins consumer builds to the workspace toolchain so that results do not depend on the default toolchain."""
    channel = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"]["channel"]
    environment = dict(os.environ, RUSTUP_TOOLCHAIN=channel)
    # `DOCS_RS` selects the documentation mode of the native build script, even when it is set to `0`.
    environment.pop("DOCS_RS", None)
    return environment


def materialize(case, dependency_sets, work):
    """Writes a fresh binary project for `case` and returns its directory."""
    project = work / "consumers" / case["id"]
    shutil.rmtree(project, ignore_errors=True)
    (project / "src").mkdir(parents=True)
    packages = workspace_packages()

    def local_path(package):
        if package not in packages:
            fail(f"case `{case['id']}`: `{package}` is not a workspace package")
        return [f'path = "{packages[package]}"']

    manifest = (
        f'[package]\nname = "{case["id"]}"\nversion = "0.0.0"\nedition = "2024"\npublish = false\n\n'
        "# An empty workspace table keeps Cargo from attaching this project to a workspace above it.\n[workspace]\n\n"
        + dependency_entries(dependency_sets[case["dependencies"]], local_path)
    )
    (project / "Cargo.toml").write_text(manifest)
    (project / "src" / "main.rs").write_text(case["program"])
    return project


def check_format(case, project, environment):
    """Checks a program against the workspace rustfmt settings at the width of the guide's code blocks."""
    width = f"max_width={CODE_WIDTH},chain_width={CODE_WIDTH}"
    command = ["rustfmt", "--check", "--edition", "2024", "--config-path", str(ROOT / "rustfmt.toml")]
    code, stdout, _ = run([*command, "--config", width, str(project / "src" / "main.rs")], env=environment)
    if code != 0:
        fail(
            f"case `{case['id']}`: the assembled program is not formatted with the workspace settings at "
            f"{CODE_WIDTH} columns. Format its sources with `--config {width}`:\n{stdout}"
        )
    # rustfmt leaves comments and string literals as they are, so their width is checked here.
    for number, line in enumerate(case["program"].split("\n"), start=1):
        if len(line) > CODE_WIDTH:
            fail(f"case `{case['id']}`: line {number} has {len(line)} columns and the limit is {CODE_WIDTH}:\n{line}")


def check_consumer(case, dependency_sets, work, timeout, measurements):
    """Runs one case as a downstream consumer and compares its output with the expected text."""
    identifier = case["id"]
    project = materialize(case, dependency_sets, work)
    environment = toolchain_environment()
    # Cases in one group share compiled dependencies. The two groups have different native inputs.
    environment["CARGO_TARGET_DIR"] = str(work / "target" / case["group"])
    check_format(case, project, environment)

    def cargo(*arguments, label):
        code, stdout, stderr = run(
            ["cargo", *arguments],
            cwd=project,
            env=environment,
            timeout=timeout,
            measurements=measurements,
            label=f"{identifier}: {label}",
        )
        return code, stdout, stderr

    code, _, stderr = cargo("generate-lockfile", label="resolve")
    if code != 0:
        fail(f"case `{identifier}`: dependency resolution failed:\n{stderr}")
    code, tree, stderr = cargo("tree", "--locked", "--edges", "normal,build", "--prefix", "none", label="tree")
    if code != 0:
        fail(f"case `{identifier}`: `cargo tree` failed:\n{stderr}")
    if case["group"] == "host":
        resolved = {line.split()[0] for line in tree.splitlines() if line.strip()}
        if native := sorted(resolved.intersection(NATIVE_PACKAGES)):
            fail(
                f"case `{identifier}`: a reference example must not depend on {', '.join(native)}. "
                f"Check the features of dependency set `{case['dependencies']}`."
            )

    action = "run" if case["check"] == "run" else "check"
    code, stdout, stderr = cargo(action, "--locked", "--quiet", label=action)
    if code != 0:
        fail(f"case `{identifier}`: `cargo {action}` failed with exit code {code}:\n{stderr[-6000:]}")
    if re.search(r"^\s*--> src/main\.rs", stderr, flags=re.MULTILINE):
        fail(f"case `{identifier}`: the compiler reported a diagnostic in the example itself:\n{stderr[-6000:]}")
    if case["check"] == "run" and "expected-output" in case:
        expected = (EXAMPLES / case["expected-output"]).read_text()
        if stdout.replace("\r\n", "\n").rstrip("\n") != expected.rstrip("\n"):
            fail(
                f"case `{identifier}`: output differs from docs/examples/{case['expected-output']}.\n"
                f"--- expected\n{expected}--- actual\n{stdout}"
            )
    print(f"  ok  {identifier} ({action})")


def check_group(group, arguments):
    cases, dependency_sets = load_cases(arguments.case)
    all_cases, _ = load_cases()
    check_includes(all_cases)
    check_region_use(all_cases)
    work = work_directory(arguments)
    measurements = []
    for case in cases:
        if case["group"] == group:
            check_consumer(case, dependency_sets, work, arguments.timeout, measurements)
    write_report(arguments, {"group": group, "commands": measurements})


# ---------------------------------------------------------------------------------------------------------------------
# The book and what it delivers
# ---------------------------------------------------------------------------------------------------------------------


def tool(name, arguments):
    path = Path(arguments.tools) / "bin" / name
    if not path.is_file():
        fail(f"`{name}` is not installed under {arguments.tools}. Run `check.py tools` for the install command.")
    return str(path)


def check_tools(arguments):
    pins = " ".join(f"{name}@{version}" for name, version in TOOLS.items())
    print(f"install with: cargo install --locked --root {arguments.tools} {pins}")
    for name, version in TOOLS.items():
        code, stdout, _ = run([tool(name, arguments), "--version"])
        reported = stdout.strip().split()[-1].lstrip("v") if code == 0 else "unknown"
        if reported != version:
            fail(f"`{name}` reports version {reported}, and this guide is pinned to {version}")
        print(f"  ok  {name} {version}")


def build_book(arguments, measurements=None):
    """Builds the book from a staged copy into a clean destination and returns the site root."""
    cases, dependency_sets = load_cases()
    check_includes(cases)
    check_region_use(cases)
    check_tools(arguments)
    work = work_directory(arguments)
    stage, site = work / "stage", work / "site"
    for directory in (stage, site):
        shutil.rmtree(directory, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy(DOCS / "book.toml", stage)
    for name in ("src", "examples", "theme"):
        if (DOCS / name).is_dir():
            shutil.copytree(DOCS / name, stage / name)
    # The logos have one home in `assets/logos`. The staged theme gets the mark as its favicon, which mdBook picks
    # up by name, and the logo that the entry page and the sidebar show.
    (stage / "theme" / "logos").mkdir()
    shutil.copy(LOGOS / "ryft-mark.svg", stage / "theme" / "favicon.svg")
    shutil.copy(LOGOS / "ryft.svg", stage / "theme" / "logos")
    # The displayed dependency entries carry the revision being documented, so they are generated for each build
    # and never tracked.
    (stage / "generated").mkdir()
    for case in cases:
        entries = displayed_dependencies(dependency_sets[case["dependencies"]])
        (stage / "generated" / f"{case['id']}.toml").write_text(entries)

    environment = dict(os.environ, PATH=f"{Path(arguments.tools) / 'bin'}{os.pathsep}{os.environ['PATH']}")
    destination = site / SITE_PREFIX
    code, stdout, stderr = run(
        [tool("mdbook", arguments), "build", str(stage), "--dest-dir", str(destination)],
        env=environment,
        measurements=measurements,
        label="mdbook build",
    )
    log = stdout + stderr
    if code != 0:
        fail(f"`mdbook build` failed:\n{log}")
    problems = [
        line
        for line in log.splitlines()
        if re.search(r"\b(WARN|ERROR)\b", line) and not any(known in line for known in KNOWN_WARNINGS)
    ]
    if problems:
        fail("`mdbook build` reported problems:\n" + "\n".join(problems))
    # mdBook copies the stylesheet named in `additional-css` and nothing beside it, so the fonts it refers to are
    # copied here. Every font the stylesheet names in WOFF2 form must then exist.
    katex = destination / "theme" / "katex"
    shutil.copytree(stage / "theme" / "katex" / "fonts", katex / "fonts")
    for stylesheet in katex.glob("*.css"):
        for font in re.findall(r"url\((fonts/[^)]+\.woff2)\)", stylesheet.read_text()):
            if not (katex / font).is_file():
                fail(f"theme/katex: the stylesheet names `{font}`, which is not in the site")
    shutil.copytree(stage / "theme" / "logos", destination / "theme" / "logos")
    return site, cases, dependency_sets


class Page(html.parser.HTMLParser):
    """Collects the code blocks, element identifiers and links of one rendered page."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks, self.identifiers, self.links, self.base = [], set(), [], None
        self.tab_keys = set()
        self.in_main = self.in_code = False
        self.current = None
        self.hidden_lines = False

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if identifier := attributes.get("id"):
            self.identifiers.add(identifier)
        if tag == "a" and attributes.get("name"):
            self.identifiers.add(attributes["name"])
        if tag == "base" and attributes.get("href"):
            self.base = attributes["href"]
        if tag == "main":
            self.in_main = True
        if tag == "div" and "tabs" in (attributes.get("class") or "").split():
            self.tab_keys.add(attributes.get("data-tabs-key"))
        for key in ("href", "src"):
            if tag in ("a", "img", "link", "script") and attributes.get(key):
                self.links.append((tag, attributes[key], self.in_main))
        if tag == "code" and self.in_pre:
            self.in_code = True
            self.current = {"classes": (attributes.get("class") or "").split(), "text": ""}
        if tag == "span" and self.in_code and "boring" in (attributes.get("class") or ""):
            self.hidden_lines = True
        if tag == "pre":
            self.in_pre = True

    in_pre = False

    def handle_endtag(self, tag):
        if tag == "code" and self.in_code:
            self.in_code = False
            self.blocks.append(self.current)
        if tag == "pre":
            self.in_pre = False
        if tag == "main":
            self.in_main = False

    def handle_data(self, data):
        if self.in_code:
            self.current["text"] += data


@functools.cache
def parse_page(path):
    page = Page()
    page.feed(path.read_text())
    return page


def normalized(text):
    return text.replace("\r\n", "\n").rstrip("\n")


def first_difference(expected, actual):
    expected_lines, actual_lines = expected.split("\n"), actual.split("\n")
    for number, (left, right) in enumerate(zip(expected_lines, actual_lines), start=1):
        if left != right:
            return f"line {number}\n    expected: {left}\n    rendered: {right}"
    return f"line count ({len(expected_lines)} expected, {len(actual_lines)} rendered)"


def require_block(page, chapter, case, what, expected, language, repeatable=False):
    """Requires one rendered block of `language` whose text equals `expected`.

    A complete program must appear exactly once. Dependency entries and expected output may be shared by several
    cases on a page, so `repeatable` only requires that they appear.
    """
    expected = normalized(expected)
    candidates = [block for block in page.blocks if f"language-{language}" in block["classes"]]
    matches = [block for block in candidates if normalized(block["text"]) == expected]
    if len(matches) == 1 or (matches and repeatable):
        return
    if len(matches) > 1:
        fail(f"{chapter}: the {what} of case `{case['id']}` appears {len(matches)} times and should appear once")
    closest = max(
        candidates,
        key=lambda block: len(set(block["text"].split("\n")) & set(expected.split("\n"))),
        default=None,
    )
    detail = "there is no block in that language" if closest is None else first_difference(
        expected, normalized(closest["text"])
    )
    fail(
        f"{chapter}: no copy target matches the {what} of case `{case['id']}`. A reader who copies the block "
        f"would not get the program that was tested. The closest `{language}` block first differs at {detail}"
    )


def check_delivered_text(site, cases, dependency_sets):
    """Compares the code a reader can copy from the built HTML with the assembled programs and manifests."""
    root = site / SITE_PREFIX
    programs = [case["program"].rstrip("\n").split("\n") for case in cases]
    outputs = {
        normalized((EXAMPLES / case["expected-output"]).read_text()) for case in cases if "expected-output" in case
    }
    for chapter in chapters():
        path = root / Path(chapter).with_suffix(".html")
        if not path.is_file():
            fail(f"{chapter}: mdBook did not produce {path.relative_to(site)}")
        page = parse_page(path)
        if "{{#" in path.read_text():
            fail(f"{chapter}: the rendered page still contains an unresolved `{{{{#...}}}}` directive")
        if page.hidden_lines:
            fail(f"{chapter}: a Rust block hides lines, so the visible code differs from the copied code")
        for block in page.blocks:
            if "ANCHOR" in block["text"]:
                fail(f"{chapter}: a rendered code block contains a region marker")
            widest = max(normalized(block["text"]).split("\n"), key=len)
            if len(widest) > COLUMN_WIDTH and normalized(block["text"]) in outputs:
                print(f"  --  {chapter}: a line of program output is {len(widest)} columns wide and will scroll")
            elif len(widest) > COLUMN_WIDTH:
                fail(
                    f"{chapter}: a code block has a line of {len(widest)} columns, and the column shows "
                    f"{COLUMN_WIDTH}:\n{widest}"
                )
            if "language-rust" not in block["classes"]:
                continue
            lines = normalized(block["text"]).split("\n")
            if not lines or lines == [""]:
                fail(f"{chapter}: a Rust block rendered empty, which is what a missing region produces")
            if not any(
                program[start : start + len(lines)] == lines
                for program in programs
                for start in range(len(program) - len(lines) + 1)
            ):
                fail(
                    f"{chapter}: a Rust block matches no checked program. Register its source in cases.toml or "
                    f"use a non-Rust language tag for pseudocode. The block starts with `{lines[0]}`"
                )
        backends = set()
        for case in cases:
            if chapter in case["shown-in"]:
                backends.add(case.get("backend"))
                require_block(page, chapter, case, "complete program", case["program"], "rust")
                entries = displayed_dependencies(dependency_sets[case["dependencies"]])
                require_block(page, chapter, case, "dependency entries", entries, "toml", repeatable=True)
            elif chapter in case["excerpted-in"]:
                require_block(page, chapter, case, "excerpt", case["excerpt"], "rust")
            else:
                continue
            if "expected-output" in case:
                output = (EXAMPLES / case["expected-output"]).read_text()
                require_block(page, chapter, case, "expected output", output, "text", repeatable=True)
        # A page that offers both backends uses the same two anchors as every other such page, inside a tab group
        # with the shared `backend` key. Links rely on the anchors, and `theme/guide.js` on the group.
        if {"reference", "xla"} <= backends:
            for anchor in BACKEND_ANCHORS.values():
                if anchor not in page.identifiers:
                    fail(f"{chapter}: a page that offers both backends needs a heading with the anchor `#{anchor}`")
            if "backend" not in page.tab_keys:
                fail(f'{chapter}: wrap the backend sections in `<div class="tabs" data-tabs-key="backend">`')
    shown = {chapter for case in cases for chapter in case["shown-in"] + case["excerpted-in"]}
    print(f"  ok  delivered text in {len(shown)} chapters matches {len(cases)} cases")


def check_links(site):
    """Resolves every local link of every page from the page's own depth, including its fragment."""
    root = site / SITE_PREFIX
    unverified, checked = set(), 0
    for path in sorted(root.rglob("*.html")):
        if path.is_relative_to(root / "api") or path.name in ("print.html", "toc.html"):
            continue
        page = parse_page(path)
        relative = path.relative_to(root)
        for tag, link, in_main in page.links:
            parts = urllib.parse.urlsplit(link)
            if parts.scheme in ("http", "https"):
                repository_file = re.match(rf"{re.escape(REPOSITORY)}/(?:blob|tree|edit)/main/([^#?]+)", link)
                if repository_file and not (ROOT / urllib.parse.unquote(repository_file.group(1))).exists():
                    fail(f"{relative}: `{link}` names a path that is not in this checkout")
                continue
            if parts.scheme or link.startswith("//"):
                continue
            target_path = urllib.parse.unquote(parts.path)
            if target_path.startswith("/"):
                if not target_path.startswith(f"/{SITE_PREFIX}/"):
                    fail(f"{relative}: absolute link `{link}` leaves the `/{SITE_PREFIX}/` prefix")
                target = site / target_path.lstrip("/")
            elif not target_path:
                # A heading's link to itself. mdBook writes these on the 404 page too, which has a `<base>`.
                target = path
            elif page.base is not None:
                target = site / page.base.strip("/") / target_path
            else:
                target = path.parent / target_path
            target = Path(os.path.normpath(target))
            if target.is_dir():
                target = target / "index.html"
            if target.is_relative_to(root / "api") and not (root / "api").is_dir():
                unverified.add(link)
                continue
            if not target.is_file():
                fail(f"{relative}: `{link}` resolves to {target.relative_to(site)}, which does not exist")
            # Compare the exact spelling, because the deployed file system is case sensitive and macOS is not.
            if target.name not in os.listdir(target.parent):
                fail(f"{relative}: `{link}` differs from the file name only by case")
            fragment = urllib.parse.unquote(parts.fragment)
            if fragment and target.suffix == ".html" and fragment not in parse_page(target).identifiers:
                fail(f"{relative}: `{link}` names the fragment `#{fragment}`, which {target.name} does not define")
            checked += 1
    print(f"  ok  {checked} local links resolve")
    if unverified:
        print(f"  --  {len(unverified)} API links are unverified because the site has no api/ directory:")
        for link in sorted(unverified):
            print(f"        {link}")


def build_api(site, arguments, measurements):
    """Builds a host-only rustdoc subset under `api/`. This is a prototype of the layout, not the Pages profile."""
    work = work_directory(arguments)
    environment = toolchain_environment()
    environment["CARGO_TARGET_DIR"] = str(work / "target" / "api")
    environment["RUSTDOCFLAGS"] = "-D rustdoc::broken_intra_doc_links"
    packages = ["ryft", "ryft-core", "ryft-kernels", "ryft-macros", "ryft-optimizers"]
    command = ["cargo", "doc", "--locked", "--lib", "--no-deps", "--no-default-features"]
    for package in packages:
        command += ["-p", package]
    code, _, stderr = run(
        command, cwd=ROOT, env=environment, timeout=arguments.timeout, measurements=measurements, label="cargo doc"
    )
    if code != 0:
        fail(f"`cargo doc` failed:\n{stderr[-6000:]}")
    shutil.copytree(work / "target" / "api" / "doc", site / SITE_PREFIX / "api")


def check_book(arguments):
    measurements = []
    site, cases, dependency_sets = build_book(arguments, measurements)
    if arguments.api:
        build_api(site, arguments, measurements)
    check_delivered_text(site, cases, dependency_sets)
    check_links(site)
    check_placeholders(arguments)
    apparent, allocated = directory_bytes(site)
    print(f"  ok  site at {site / SITE_PREFIX} ({apparent:,} bytes in files, {allocated:,} bytes on disk)")
    write_report(arguments, {"commands": measurements, "site_bytes": apparent, "site_disk_bytes": allocated})
    return site


class PrefixedHandler(http.server.SimpleHTTPRequestHandler):
    """Serves the site root so that the book answers under the deployed prefix, including its 404 page."""

    def send_error(self, code, message=None, explain=None):
        not_found = Path(self.directory) / SITE_PREFIX / "404.html"
        if code == 404 and not_found.is_file():
            body = not_found.read_bytes()
            self.send_response(404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().send_error(code, message, explain)


class PreviewServer(http.server.ThreadingHTTPServer):
    # A page asks for about ten files at once. The default queue of five resets some of those connections on a busy
    # machine, and a page then loads without one of its scripts.
    request_queue_size = 64


def serve(arguments):
    site = check_book(arguments) if not arguments.no_build else work_directory(arguments) / "site"
    handler = functools.partial(PrefixedHandler, directory=str(site))
    with PreviewServer(("127.0.0.1", arguments.port), handler) as server:
        print(f"serving http://127.0.0.1:{arguments.port}/{SITE_PREFIX}/ (Ctrl-C to stop)", flush=True)
        server.serve_forever()


# ---------------------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------------------


def work_directory(arguments):
    """Returns the directory for staged sources, consumer projects, their target directories and the site."""
    work = Path(arguments.work_dir).resolve()
    if work.is_relative_to(ROOT):
        fail(f"the work directory {work} must be outside the repository, so that no build shares its `target`")
    work.mkdir(parents=True, exist_ok=True)
    return work


def write_report(arguments, report):
    if arguments.report:
        Path(arguments.report).write_text(json.dumps(report, indent=2) + "\n")


def assemble(arguments):
    cases, dependency_sets = load_cases(arguments.case)
    work = work_directory(arguments)
    for case in cases:
        project = materialize(case, dependency_sets, work)
        print(f"  ok  {case['id']} -> {project}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["tools", "assemble", "host", "xla-cpu", "book", "serve"])
    parser.add_argument("--case", action="append", help="check only this case (repeatable)")
    parser.add_argument(
        "--work-dir",
        default=os.environ.get("RYFT_DOCS_WORK_DIR", str(Path(tempfile.gettempdir()) / "ryft-docs")),
        help="directory outside the repository for staged sources, consumer builds and the site",
    )
    parser.add_argument(
        "--tools",
        default=os.environ.get("RYFT_DOCS_TOOLS", str(DOCS / "target" / "tools")),
        help="Cargo install root that holds the pinned mdBook tools",
    )
    parser.add_argument("--timeout", type=int, default=600, help="seconds allowed for each Cargo command")
    parser.add_argument("--api", action="store_true", help="also build the host-only rustdoc subset under api/")
    parser.add_argument(
        "--reject-placeholders", action="store_true", help="fail if a chapter is still a placeholder, for publishing"
    )
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--no-build", action="store_true", help="serve the existing site without rebuilding")
    parser.add_argument("--report", help="write timings and sizes to this JSON file")
    arguments = parser.parse_args()
    commands = {
        "tools": check_tools,
        "assemble": assemble,
        "host": functools.partial(check_group, "host"),
        "xla-cpu": functools.partial(check_group, "xla-cpu"),
        "book": check_book,
        "serve": serve,
    }
    try:
        commands[arguments.command](arguments)
    except CheckFailure as failure:
        print(f"FAILED: {failure}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()

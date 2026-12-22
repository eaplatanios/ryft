# Code Cards

A code card is an image of highlighted Rust code, optionally followed by what it prints, under the Ryft wordmark. Use
one when a post, a slide or an announcement needs a code example as a picture. [The renderer](render.py) turns a
plain text source into an SVG by filling in [the template](template.svg). The cards of the X announcement thread are
in [x-announcement-12-2026](x-announcement-12-2026) and serve as examples.

## Write a Source

A source starts with optional fields and continues with one or more sections. Each section starts with a line of five
equal signs and a kind. A `rust` section is highlighted as Rust code. Any other kind is shown as an output panel with
the kind as its label, so `prints` gives a panel labeled PRINTS.

```text
title: Transforms produce programs you can read
footer: From the Transforms and Programs chapter of the guide.

===== rust
let (_, program) = trace(energy, samples.clone())?;
println!("{program}");
===== prints
lambda %0:f32[3] .
let %1:f32[3] = mul %0 %0
    %2:f32[] = reduce [kind=sum, axes=[0]] %1
in (%2)
```

The title appears to the right of the wordmark and the footer under the last section. Both stay on one line, so keep
the title under about 60 characters and the footer under about 120. Lines of code do not wrap either. The renderer
starts at 26 pixels and shrinks the font until the longest line fits, which keeps lines of up to 75 characters at full
size. Set `font-size` to start from a smaller size and make several cards match.

## Render

Run the renderer from the repository root with Python 3.9 or newer. It needs no packages.

```sh
python3 assets/code-cards/render.py assets/code-cards/x-announcement-12-2026/post-5-kernel.txt
```

This writes `post-5-kernel.svg` beside the source and prints its size. A card is 1400 pixels wide and as tall as its
content. Pass several sources to render them together.

An SVG keeps its text as text, so it uses the fonts of the machine that shows it. The template asks for SF Mono first
and falls back to JetBrains Mono, Menlo and other monospaced fonts. X and most other sites do not accept SVG uploads,
so add `--png` to also write a PNG at twice the size.

```sh
python3 assets/code-cards/render.py --png assets/code-cards/x-announcement-12-2026/post-5-kernel.txt
```

The PNG is rendered by Chrome with the fonts of this machine. If the renderer reports that it found no Chromium
browser, set `CHROME` to the path of one.

## Change the Look

Colors and fonts are CSS rules at the top of [the template](template.svg). Each highlighted kind of text has a class
there, i.e., `comment`, `keyword`, `type`, `call`, `macro`, `number`, `string`, `attribute` and `key`. Sizes and
spacing are constants at the top of [the renderer](render.py). The wordmark comes from
[the Ryft logo](../logos/ryft.svg) in the colors of its dark theme. After a change, render the sources again.

## Check

```sh
python3 assets/code-cards/render_test.py
```

The tests cover the source parser, the highlighter and the structure of a rendered card. They do not compare images, so
look at the cards in [x-announcement-12-2026](x-announcement-12-2026) after changing the template or the layout.

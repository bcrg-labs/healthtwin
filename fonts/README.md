<!--
SPDX-FileCopyrightText: 2026 HealthTwin contributors
SPDX-License-Identifier: CC-BY-4.0
-->

# Fonts of the page

The page that `run.py` builds loads nothing from the network, so it embeds its two
typefaces. The files here are cut-down copies ("subsets") of the official releases:
the characters of English text, numbers and a few signs, and only the weights the
page uses. Code and file names on the page use the monospace font of the system.

The fonts are not covered by the licences of this repository. Both are under the SIL
Open Font License, Version 1.1; the licence text of each is next to it.

| File | Typeface | Weight | Bytes | SHA-256 |
| --- | --- | --- | --- | --- |
| `Inter-400.woff2` | Inter 4.1 | 400 | 12772 | `485a8e7fc690bc36c4822559f1e87568a5d68a77ac8e86c70389d42bc0e6ff96` |
| `Inter-500.woff2` | Inter 4.1 | 500 | 13104 | `960cc7aed9cc6eeb9a27ab3080f31cb5ce77d8888764094d051b07064ea2282d` |
| `Inter-600.woff2` | Inter 4.1 | 600 | 13104 | `fbf770652623124640ee091c9a39feeee31f23daac62c2e4d80cce576c140755` |
| `SpaceGrotesk-500-700.woff2` | Space Grotesk 2.0.0 | 500 to 700 (variable) | 17236 | `3e11c0d50d3f477f0a48d0462ef7d108e5a68cff29043e185a6433fb2dd34f89` |

Together 56,216 bytes.

## Sources

Only the official GitHub releases were used.

| Typeface | Copyright | Downloaded archive | SHA-256 of the archive | Licence text |
| --- | --- | --- | --- | --- |
| Inter | Copyright (c) 2016 The Inter Project Authors (https://github.com/rsms/inter) | https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip | `9883fdd4a49d4fb66bd8177ba6625ef9a64aa45899767dde3d36aa425756b11e` | `Inter-OFL.txt` |
| Space Grotesk | Copyright 2020 The Space Grotesk Project Authors (https://github.com/floriankarsten/space-grotesk) | https://github.com/floriankarsten/space-grotesk/releases/download/2.0.0/SpaceGrotesk-2.0.0.zip | `53b415577d4139248555300710bea0d268c7a5be67b93de53b716a9736cabffd` | `SpaceGrotesk-OFL.txt` |

Both archives were downloaded on 2026-11-22. Taken from them: `extras/ttf/Inter-Regular.ttf`,
`Inter-Medium.ttf` and `Inter-SemiBold.ttf`, and `ttf/SpaceGrotesk[wght].ttf`.

## Changes made

The licence asks that changes be stated. `scripts/subset_fonts.py` made these files
from the archives and changed the fonts as follows:

- only 211 characters are kept (Basic Latin, Latin-1, a few punctuation marks, arrows
  and mathematical signs, superscript digits);
- of the layout features only kerning, tabular figures and the composition of
  accented letters are kept; hinting is removed;
- the weight axis of Space Grotesk is limited to 500 to 700;
- the files are stored as `woff2`.

Neither licence text declares a Reserved Font Name, so the family names are unchanged.

## Making them again

```sh
pip install -e ".[dev]"        # brings fonttools and brotli
python scripts/subset_fonts.py --inter Inter-4.1.zip --space-grotesk SpaceGrotesk-2.0.0.zip
```

The script refuses an archive whose SHA-256 differs from the one above, opens no
connection, and writes the same bytes each time. Building the page needs neither the
script nor `brotli`: it embeds the committed files.

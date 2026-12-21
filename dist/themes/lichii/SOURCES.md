# Sources of the lichii package

A port of the look of the Lichii launcher, `zortos293/lichii` at commit `faafd6d7` (settings window: `65dcfd9e`).
Only the files below come from it; the layout (`theme.json`) follows Vibeden's v1 theme format, and
the package is the one in `xDarkWindx/Vibeden` (`dist/themes/lichii`, `32e6f9e3`) with VibeRden's name, settings
pages and Portuguese texts.

| Files | Origin | License |
| --- | --- | --- |
| `lichii-dark.qss` | `dist/qt_themes/lichii/style.qss`: its colors became `@token@` names (`sheetTokens` in `theme.json`, values from `src/lichii/spotlight/theme.h`), `:/lichii/icons/` urls point at `qss/`, the overlay applet rules are left out, and a section for this layout's object names is added at the end | GPL-3.0-or-later (Lichii Project; the header of `style.qss`) |
| `qss/*.png` | `dist/qt_themes/lichii/icons/` (the sheet's arrows, checks and chevrons) | GPL-3.0-or-later (the Lichii repository's license; no separate entry in its `.reuse/dep5`) |
| `icons/dark/*.png` | `dist/qt_themes/lichii/spotlight/icons/` (Phosphor glyphs), recolored white, the alpha kept; the settings categories take Lichii's category tints | MIT, Copyright 2023 Phosphor Icons (Lichii's `.reuse/dep5`) |
| `fonts/Lexend-*.ttf` | `dist/qt_themes/lichii/spotlight/fonts/`, unmodified (same git blobs) | OFL-1.1, Copyright 2018 The Lexend Project Authors (https://github.com/googlefonts/lexend); text in `fonts/OFL-1.1.txt` |
| `fonts/CalSans-Regular.ttf` | `dist/qt_themes/lichii/spotlight/fonts/`, unmodified | OFL-1.1, Copyright 2021 The Cal Sans Project Authors (https://github.com/calcom/font) |

Phosphor Icons, MIT License: Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The
above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

To change the package, edit these files directly; the section for this layout starts at "The launcher of this
package's layout" in `lichii-dark.qss`. Lichii's light mode is not ported.

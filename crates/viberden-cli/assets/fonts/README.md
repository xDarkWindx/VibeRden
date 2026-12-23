# Built-in shared fonts

Served by `pl:u` when the user does not supply the console fonts with `--shared-font-dir`.

- `OpenSans-Regular.ttf`: Open Sans, Google Corporation, Apache License 2.0
  (<http://www.apache.org/licenses/LICENSE-2.0>). Latin, Greek and Cyrillic only.
- `TextComplete.ttf`: Open Sans changed by this project to add the shapes, arrows and full-width
  forms of a Japanese font, which is the one games get. Rebuild it with
  `python tools/fonts/complete.py text OpenSans-Regular.ttf TextComplete.ttf`.
- `YuzuOSSExtension.ttf`: button glyphs by the yuzu Emulator Project, GPL-2.0-or-later.
- `SymbolsComplete.ttf`: the font above with a glyph for every code from U+E000 to U+E1FF, which is
  the one games get. Rebuild it with
  `python tools/fonts/complete.py extension YuzuOSSExtension.ttf SymbolsComplete.ttf`.

`OpenSans-Regular.ttf` and `YuzuOSSExtension.ttf` were extracted unchanged from `Vibeden` `src/core/file_sys/system_archive/data/`.

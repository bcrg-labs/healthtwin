from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "fonts"

ARCHIVES = {
    "inter": ("https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip",
              "9883fdd4a49d4fb66bd8177ba6625ef9a64aa45899767dde3d36aa425756b11e"),
    "space-grotesk": ("https://github.com/floriankarsten/space-grotesk/releases/download/2.0.0/SpaceGrotesk-2.0.0.zip",
                      "53b415577d4139248555300710bea0d268c7a5be67b93de53b716a9736cabffd"),
}
FONTS = {
    "Inter-400.woff2": ("inter", "extras/ttf/Inter-Regular.ttf", None),
    "Inter-500.woff2": ("inter", "extras/ttf/Inter-Medium.ttf", None),
    "Inter-600.woff2": ("inter", "extras/ttf/Inter-SemiBold.ttf", None),
    "SpaceGrotesk-500-700.woff2": ("space-grotesk", "SpaceGrotesk-2.0.0/ttf/SpaceGrotesk[wght].ttf", (500, 700)),
}
LICENCES = {"inter": ("LICENSE.txt", "Inter-OFL.txt"),
            "space-grotesk": ("SpaceGrotesk-2.0.0/OFL.txt", "SpaceGrotesk-OFL.txt")}

UNICODES = (list(range(0x20, 0x7F)) + list(range(0xA0, 0x100))
            + [0x2013, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2026,
               0x2190, 0x2192, 0x2212, 0x221A, 0x2264, 0x2265]
            + list(range(0x2070, 0x207A)))
FEATURES = ["kern", "tnum", "ccmp", "mark", "mkmk"]


def read_archive(path: Path, name: str) -> zipfile.ZipFile:
    data = path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != ARCHIVES[name][1]:
        raise SystemExit(f"{path.name}: SHA-256 {got} is not the recorded {ARCHIVES[name][1]}; "
                         f"download {ARCHIVES[name][0]}")
    return zipfile.ZipFile(io.BytesIO(data))


def subset(ttf: bytes, weights: tuple[int, int] | None) -> bytes:
    from fontTools import subset as st
    from fontTools.ttLib import TTFont
    font = TTFont(io.BytesIO(ttf), recalcTimestamp=False)
    if weights is not None:
        from fontTools.varLib import instancer
        font = instancer.instantiateVariableFont(font, {"wght": weights})
    options = st.Options()
    options.layout_features = FEATURES
    options.hinting = False
    options.desubroutinize = True
    options.notdef_outline = True
    options.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14]
    options.recalc_timestamp = False
    options.flavor = "woff2"
    worker = st.Subsetter(options)
    worker.populate(unicodes=UNICODES)
    worker.subset(font)
    out = io.BytesIO()
    font.flavor = "woff2"
    font.save(out)
    return out.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description="Make the small font files in ``fonts/`` from the official release archives.")
    ap.add_argument("--inter", required=True, help="the downloaded Inter-4.1.zip")
    ap.add_argument("--space-grotesk", required=True, help="the downloaded SpaceGrotesk-2.0.0.zip")
    args = ap.parse_args()
    archives = {"inter": read_archive(Path(args.inter), "inter"),
                "space-grotesk": read_archive(Path(args.space_grotesk), "space-grotesk")}
    OUT.mkdir(exist_ok=True)
    total = 0
    for name, (archive, member, weights) in FONTS.items():
        data = subset(archives[archive].read(member), weights)
        (OUT / name).write_bytes(data)
        total += len(data)
        print(f"{name:30s} {len(data):7d} bytes  sha256 {hashlib.sha256(data).hexdigest()}")
    for archive, (member, name) in LICENCES.items():
        (OUT / name).write_bytes(archives[archive].read(member))
        print(f"{name:30s} copied from {member}")
    print(f"total {total} bytes")


if __name__ == "__main__":
    main()

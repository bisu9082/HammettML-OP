"""Prepare submission artwork for Taylor & Francis.

Converts the figures produced by the analysis scripts into the formats the
journal lists as preferred: TIFF, RGB, flattened onto white, with the physical
width fixed so that the stated resolution is the one the figure is printed at.
No pixel data is resampled; only the colour model and the resolution tag change.
"""
import os
from PIL import Image

OUT = "submission"
WIDTH_MM = 175.0          # double-column width
MM_PER_IN = 25.4
GA_WIDTH_PX = 525         # graphical abstract, journal maximum

FIGURES = [
    ("ms/figures/fig_binding3.png",     "Figure1.tif"),
    ("ms/figures/fig1_lfer.png",        "Figure2.tif"),
    ("ms/figures/fig_axes.png",         "Figure3.tif"),
    ("ms/figures/fig4_coverage.png",    "Figure4.tif"),
    ("ms/si/figS1_sensitivity.png",     "FigureS1.tif"),
]

def flatten(im):
    """Composite any alpha onto white and return RGB."""
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert("RGB")

def main():
    os.makedirs(OUT, exist_ok=True)
    for src, dst in FIGURES:
        im = flatten(Image.open(src))
        dpi = im.width / (WIDTH_MM / MM_PER_IN)
        path = os.path.join(OUT, dst)
        im.save(path, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
        print(f"{dst:16s} {im.width}x{im.height} px  {dpi:.0f} dpi  "
              f"{WIDTH_MM:.0f} x {im.height/im.width*WIDTH_MM:.0f} mm  "
              f"{os.path.getsize(path)/1e6:.1f} MB")

    im = flatten(Image.open("ms/figures/toc_graphic.png"))
    h = round(im.height * GA_WIDTH_PX / im.width)
    im = im.resize((GA_WIDTH_PX, h), Image.LANCZOS)
    path = os.path.join(OUT, "GraphicalAbstract.png")
    im.save(path, format="PNG")
    print(f"{'GraphicalAbstract':16s} {im.width}x{im.height} px  "
          f"{os.path.getsize(path)/1e3:.0f} kB")

if __name__ == "__main__":
    main()

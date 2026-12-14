"""Convert NEU-DET (Pascal VOC XML) to YOLO format with a fixed 70/15/15 split.

Run from the repo root:  python scripts/prepare_neu_det.py
Expects the unzipped Kaggle download anywhere under data/raw/.
"""
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]
RAW, OUT = Path("data/raw"), Path("data/neu-det")

images = {p.stem: p for p in RAW.rglob("*.jpg")}
xmls = {x.stem: x for x in RAW.rglob("*.xml")}
pairs = sorted((images[s], x) for s, x in xmls.items() if s in images)
print(f"{len(xmls)} XML files, {len(pairs)} with a matching image")  # expect about 1800

random.seed(42)
random.shuffle(pairs)
n = len(pairs)
splits = {
    "train": pairs[: int(0.7 * n)],
    "val": pairs[int(0.7 * n): int(0.85 * n)],
    "test": pairs[int(0.85 * n):],
}

for split, items in splits.items():
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    for img, xml in items:
        w, h = Image.open(img).size
        lines = []
        for obj in ET.parse(xml).getroot().iter("object"):
            name = obj.find("name").text.strip().lower().replace("-", "_")
            b = obj.find("bndbox")
            x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            lines.append(
                f"{CLASSES.index(name)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
            )
        shutil.copy(img, OUT / "images" / split / img.name)
        (OUT / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines))
    print(split, len(items))

names = "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
(OUT / "data.yaml").write_text(
    f"path: {OUT.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}"
)
print("Wrote", OUT / "data.yaml")

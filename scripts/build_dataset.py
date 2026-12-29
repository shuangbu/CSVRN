"""Assemble the CSVRN dataset: sketches + Blender-rendered projection views.

The sketch dataset provides the sketches and the view file names
(<name>_fake.png) together with the train1/test1 split.  Every view slot is
replaced by the 256x256 projection view rendered from the corresponding ESB
model (see projection_views/).  Class folders, splits and file names stay
identical, so the loaders work unchanged.

    python scripts/build_dataset.py --sketches /path/to/datasets \\
                                    --renders projection_views \\
                                    --out datasets_render

Mapping:
    dataset view name  "<class> <model>.<view>_fake.png"
    projection view    "projection_views/<class>/<class> <model>.<view>.png"

The projection views were produced by scripts/render_projection_views.py
(Blender 2.79), driven by scripts/batch_render_projection_views.ps1.
"""
import argparse
import os
import re
import shutil

# dataset folder "BackDoors" vs ESB folder "Back Doors"
ALIAS = {"BackDoors": "Back Doors"}
VIEW_RE = re.compile(r"^(?P<name>.+?) (?P<model>\d+)\.(?P<view>\d+)_fake\.png$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sketches", required=True,
                    help="original dataset root with train1/ and test1/")
    ap.add_argument("--renders", default="projection_views",
                    help="folder with the per-class rendered view PNGs")
    ap.add_argument("--out", default="datasets_render")
    args = ap.parse_args()

    stats = {"sketch": 0, "view": 0, "missing": []}
    for split in ("train1", "test1"):
        src_split = os.path.join(args.sketches, split)
        if not os.path.isdir(src_split):
            print("WARNING: missing", src_split)
            continue
        for cls in sorted(os.listdir(src_split)):
            src_cls = os.path.join(src_split, cls)
            if not os.path.isdir(src_cls):
                continue
            dst_cls = os.path.join(args.out, split, cls)
            os.makedirs(dst_cls, exist_ok=True)
            for fn in sorted(os.listdir(src_cls)):
                if not fn.lower().endswith(".png"):
                    continue
                m = VIEW_RE.match(fn)
                if m:
                    rc = ALIAS.get(cls, cls)
                    render = os.path.join(
                        args.renders, rc,
                        "{} {}.{}.png".format(rc, m["model"], m["view"]))
                    if not os.path.exists(render):
                        stats["missing"].append(render)
                        continue
                    shutil.copyfile(render, os.path.join(dst_cls, fn))
                    stats["view"] += 1
                else:
                    shutil.copyfile(os.path.join(src_cls, fn),
                                    os.path.join(dst_cls, fn))
                    stats["sketch"] += 1

    print("sketches copied :", stats["sketch"])
    print("views replaced  :", stats["view"])
    print("missing renders :", len(stats["missing"]))
    for p in stats["missing"][:5]:
        print("  ", p)


if __name__ == "__main__":
    main()

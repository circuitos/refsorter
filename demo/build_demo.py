#!/usr/bin/env python3
"""Builds the public demo wiki: python demo/build_demo.py <output folder>

Draws a small library of abstract sample images, then runs the real `prepare`
and `build` steps of local_wiki.py on it. No image from anyone's library is used.
The one thing it fakes is the CLIP model, which is too large for this job: tags
and "more like this" come from what the generator knows it drew.
"""
import math
import random
import shutil
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import local_index as L  # noqa: E402
import local_wiki as W  # noqa: E402

PALETTES = {
    "ember": ("#1b1012", "#d8412f", "#f2a33a", "#f6e7cf"),
    "harbour": ("#0f2233", "#1f6f8b", "#8fc1c9", "#f3f1e7"),
    "meadow": ("#f4f1de", "#3f7d4e", "#e2b93b", "#22372b"),
    "orchid": ("#241436", "#8a4fbf", "#e58fb1", "#f7edf4"),
    "ink": ("#f5f5f2", "#161616", "#8a8a88", "#cfcfcb"),
    "signal": ("#fbfaf6", "#1d4ed8", "#ef4444", "#111827"),
}
S = 720


def rings(d, c, r):
    n = r.randint(5, 11)
    for i in range(n, 0, -1):
        q = S * 0.44 * i / n
        d.ellipse((S / 2 - q, S / 2 - q, S / 2 + q, S / 2 + q), fill=c[1 + i % 3])


def burst(d, c, r):
    n = r.choice((12, 18, 24, 36))
    for i in range(n):
        a, b = 2 * math.pi * i / n, 2 * math.pi * (i + 0.5) / n
        d.polygon([(S / 2, S / 2), (S / 2 + S * math.cos(a), S / 2 + S * math.sin(a)),
                   (S / 2 + S * math.cos(b), S / 2 + S * math.sin(b))], fill=c[1 + i % 2])
    d.ellipse((S * .38, S * .38, S * .62, S * .62), fill=c[3])


def waves(d, c, r):
    amp, f, n = r.uniform(12, 34), r.uniform(1.5, 4), r.randint(9, 18)
    for i in range(n):
        y = S * (i + .5) / n
        d.line([(x, y + amp * math.sin(f * 2 * math.pi * x / S + i * .5)) for x in range(0, S + 8, 8)],
               fill=c[1 + i % 3], width=r.randint(6, 16))


def dots(d, c, r):
    n = r.randint(7, 13)
    for y in range(n):
        for x in range(n):
            q = S / n * (.14 + .3 * abs(math.sin(x * .5 + y * .35)))
            cx, cy = S * (x + .5) / n, S * (y + .5) / n
            d.ellipse((cx - q, cy - q, cx + q, cy + q), fill=c[1 + (x + y) % 3])


def checks(d, c, r):
    n = r.randint(5, 10)
    for y in range(n):
        for x in range(n):
            if (x + y) % 2:
                d.rectangle((S * x / n, S * y / n, S * (x + 1) / n, S * (y + 1) / n), fill=c[1 + (x * y) % 3])


def network(d, c, r):
    p = [(r.uniform(.08, .92) * S, r.uniform(.08, .92) * S) for _ in range(r.randint(16, 28))]
    for a in p:
        for b in sorted(p, key=lambda q: math.hypot(a[0] - q[0], a[1] - q[1]))[1:4]:
            d.line((a, b), fill=c[2], width=4)
    for x, y in p:
        q = r.uniform(7, 20)
        d.ellipse((x - q, y - q, x + q, y + q), fill=c[1])


def triangles(d, c, r):
    n = r.randint(4, 8)
    s = S / n
    for y in range(n):
        for x in range(n):
            a = [(x * s, y * s), ((x + 1) * s, y * s), ((x + 1) * s, (y + 1) * s), (x * s, (y + 1) * s)]
            a.pop(r.randrange(4))
            d.polygon(a, fill=c[r.randint(1, 3)])


def spiral(d, c, r):
    turns = r.uniform(4, 8)
    for i in range(1400):
        t = i / 1400
        a, q = turns * 2 * math.pi * t, S * .45 * t
        w = 4 + 14 * t
        x, y = S / 2 + q * math.cos(a), S / 2 + q * math.sin(a)
        d.ellipse((x - w, y - w, x + w, y + w), fill=c[1 + int(t * 3) % 3])


def bars(d, c, r):
    n = r.randint(7, 14)
    for i in range(n):
        h = r.uniform(.15, .8) * S
        d.rectangle((S * (.1 + .8 * i / n), S * .9 - h, S * (.1 + .8 * (i + .7) / n), S * .9), fill=c[1 + (i % 4 == 0)])
    d.line((S * .08, S * .9, S * .93, S * .9), fill=c[3], width=5)


def dial(d, c, r):
    for k, w in ((.42, 26), (.33, 14), (.24, 36)):
        a = r.randint(0, 360)
        q = S * k
        box = (S / 2 - q, S / 2 - q, S / 2 + q, S / 2 + q)
        d.arc(box, 0, 360, fill=c[2], width=3)
        d.arc(box, a, a + r.randint(80, 260), fill=c[1], width=w)
    a = r.uniform(0, 6.28)
    d.line((S / 2, S / 2, S / 2 + S * .3 * math.cos(a), S / 2 + S * .3 * math.sin(a)), fill=c[3], width=8)


# folder, painter, medium hashtag, style hashtag, concepts from design_concepts.json
KINDS = [
    ("Posters", "rings", rings, "poster", "minimalist", [("motif", "concentric-circles"), ("look", "flat-vector"), ("layout", "centered-symmetric")]),
    ("Posters", "burst", burst, "poster", "retro-60s-70s", [("motif", "radial-burst"), ("look", "retro-vintage"), ("layout", "centered-symmetric")]),
    ("Posters", "spiral", spiral, "poster", "psychedelic", [("motif", "spiral"), ("look", "flat-vector")]),
    ("Patterns", "waves", waves, "pattern", "psychedelic", [("motif", "wave-lines"), ("format", "pattern-texture"), ("layout", "full-bleed")]),
    ("Patterns", "dots", dots, "pattern", "pop-art", [("motif", "circle-grid"), ("format", "pattern-texture"), ("look", "halftone")]),
    ("Patterns", "checks", checks, "pattern", "flat-modern", [("motif", "checkerboard"), ("format", "pattern-texture"), ("motif", "repeating-tiles")]),
    ("Patterns", "triangles", triangles, "pattern", "flat-modern", [("motif", "triangle-shapes"), ("format", "pattern-texture")]),
    ("Diagrams", "network", network, "dataviz", "neo-modern", [("motif", "network-nodes"), ("format", "data-visualization")]),
    ("Diagrams", "bars", bars, "dataviz", "minimalist", [("format", "data-visualization"), ("look", "flat-vector")]),
    ("Interfaces", "dial", dial, "fui-hud", "futurist-scifi", [("motif", "dial-gauge"), ("format", "fui-hud"), ("mood", "cold-technical")]),
]
NOTE = ('<p style="margin:0;padding:8px 14px;border-bottom:1px solid var(--line);color:var(--mute)">'
        'Demo of refsorter\'s design wiki. A script drew every image. The colours are measured by the '
        'real code; the tags and matches are set by the script, not by the CLIP model.</p>')


def draw_library(root):
    known = {(g, lb) for g, v in L.load_json(W.CONCEPTS_FILE, {})["groups"].items() for lb in v["labels"]}
    paths, emb, concepts, hashtags = [], [], {}, {}
    r = random.Random(7)
    for k, (folder, name, paint, medium, style, tags) in enumerate(KINDS):
        missing = [t for t in tags if t not in known]
        if missing:
            raise SystemExit(f"Not in design_concepts.json: {missing}")
        for j, (pal, colors) in enumerate(PALETTES.items()):
            rel = f"{folder}/{name}-{pal}.jpg"
            (root / folder).mkdir(parents=True, exist_ok=True)
            im = Image.new("RGB", (S, S), colors[0])
            paint(ImageDraw.Draw(im), colors, r)
            im.save(root / rel, quality=88)
            v = np.zeros(len(KINDS) + len(PALETTES) + 4, dtype=np.float32)
            v[k], v[len(KINDS) + j] = 1.0, 0.55
            v[-4 + sorted({x[0] for x in KINDS}).index(folder)] = 0.4
            paths.append(rel)
            emb.append(v)
            concepts[rel] = [[g, lb, 3.0] for g, lb in tags]
            hashtags[rel] = {"medium": [[medium, 1.0, "f"]], "style": [[style, 1.0, "f"]]}
    d = L.index_dir(root)
    np.savez(d / "shard_00000.npz", paths=np.array(paths), emb=np.stack(emb))
    L.save_json(d / W.CONCEPTS_OUT, concepts)
    L.save_json(d / W.HASHTAGS_OUT, hashtags)


def main():
    out = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "Sample design"
        root.mkdir()
        draw_library(root)
        W.cmd_prepare(Namespace(root=str(root), recolor=False, limit=0, workers=4))
        W.cmd_build(Namespace(root=str(root)))
        page = (root / "design_wiki.html").read_text(encoding="utf-8")
        if page.count("<main>") != 1:
            raise SystemExit("The wiki template changed: no place for the demo note")
        out.mkdir(parents=True, exist_ok=True)
        (out / "index.html").write_text(page.replace("<main>", NOTE + "\n<main>"), encoding="utf-8")
        for folder in sorted({k[0] for k in KINDS}):
            shutil.copytree(root / folder, out / folder)
        shutil.copytree(root / L.DB_DIR / W.THUMBS, out / L.DB_DIR / W.THUMBS)


if __name__ == "__main__":
    main()

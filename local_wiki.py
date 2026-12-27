#!/usr/bin/env python3
"""local_wiki.py - a browsable, searchable wiki for a non-painting image library.

Built entirely from local data (no API, no tokens). It reads the CLIP index made
by local_index.py and, when present, the vision-model descriptions made by
local_describe.py, and writes one self-contained page, `design_wiki.html`, next
to the images.

  prepare   thumbnails + real pixel colours for every image (resumable)
  concepts  tag every image from design_concepts.json (CLIP, calibrated)
  build     write design_wiki.html (cheap: re-run any time)
  serve     open the wiki through a tiny local server so the search box also
            understands free text ("green sci-fi interface") via CLIP

  python local_wiki.py prepare  "D:\\Dropbox\\! REF\\Design"
  python local_wiki.py concepts "D:\\Dropbox\\! REF\\Design"
  python local_wiki.py build    "D:\\Dropbox\\! REF\\Design"
  python local_wiki.py serve    "D:\\Dropbox\\! REF\\Design"

Originals are only read. Everything generated lives in <library>\\_database.
"""

import argparse
import colorsys
import hashlib
import json
import os
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

import local_index as L

CONCEPTS_FILE = Path(__file__).with_name("design_concepts.json")
TEMPLATE_FILE = Path(__file__).with_name("templates") / "design_wiki.html"
THUMB_SIDE = 360
THUMBS = "thumbs"
VISUAL = "visual.json"
CONCEPTS_OUT = "concepts.json"
NEIGHBORS = 12
Image.MAX_IMAGE_PIXELS = None  # these are the user's own files


def save_json_retry(path, obj, tries=40):
    """save_json, but patient: Dropbox briefly locks files it is syncing."""
    for k in range(tries):
        try:
            L.save_json(path, obj)
            return
        except PermissionError:
            time.sleep(0.5)
    L.save_json(path, obj)


def tid(path):
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------- pixel colour

HUES = [(15, "red"), (40, "orange"), (70, "yellow"), (165, "green"),
        (200, "teal"), (260, "blue"), (300, "purple"), (345, "pink"), (361, "red")]


def bucket_names(h, s, v):
    """Vectorised colour-name index per pixel. Returns (names list, int array)."""
    names = ["black", "white", "gray", "red", "orange", "yellow", "green", "teal",
             "blue", "purple", "pink", "brown"]
    out = np.full(h.shape, 2, dtype=np.int8)                   # gray by default
    chroma = (s >= 0.16) & (v >= 0.16)
    deg = h * 360.0
    idx = np.full(h.shape, 3, dtype=np.int8)
    lo = 0
    for hi, nm in HUES:
        m = (deg >= lo) & (deg < hi)
        idx[m] = names.index(nm)
        lo = hi
    brown = (idx == names.index("orange")) & (v < 0.55)
    idx[brown] = names.index("brown")
    out[chroma] = idx[chroma]
    out[(v < 0.16)] = 0
    out[(s < 0.10) & (v > 0.88)] = 1
    return names, out


def analyse_colors(im):
    """Colour facts from a small copy of the image."""
    small = im.copy()
    small.thumbnail((64, 64))
    rgb = np.asarray(small, dtype=np.float32) / 255.0
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    names, bi = bucket_names(h, s, v)
    n = bi.size
    share = np.bincount(bi.ravel(), minlength=len(names)) / n
    chroma_names = [i for i, nm in enumerate(names) if nm not in ("black", "white", "gray")]
    cols = [names[i] for i in np.argsort(-share) if share[i] >= 0.10]
    if not cols:
        cols = [names[int(np.argmax(share))]]
    swatches = []
    for i in np.argsort(-share)[:4]:
        if share[i] < 0.06:
            continue
        m = bi == i
        r, g, b = (rgb[..., k][m].mean() for k in range(3))
        swatches.append("#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255)))
    tone = []
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    mv, sv = float(lum.mean()), float(lum.std())
    n_chroma = sum(share[i] >= 0.08 for i in chroma_names)
    sat = float(s[v >= 0.16].mean()) if (v >= 0.16).any() else 0.0
    if mv < 0.28:
        tone.append("dark")
    elif mv > 0.72:
        tone.append("light")
    if sv > 0.30:
        tone.append("high-contrast")
    if n_chroma == 0:
        tone.append("black-and-white" if sat < 0.12 else "monochrome")
    elif n_chroma == 1:
        tone.append("one-colour")
    elif n_chroma >= 4:
        tone.append("multicolour")
    if sat > 0.65 and mv > 0.35:
        tone.append("vivid")
    return cols, swatches, tone


# -------------------------------------------------------------------- prepare

def process_one(root, rel, thumbs_dir):
    src = os.path.join(root, rel.replace("/", os.sep))
    dst = thumbs_dir / (tid(rel) + ".jpg")
    with Image.open(src) as im0:
        w, h = im0.size
    im = L.load_image(src)
    cols, sw, tone = analyse_colors(im)
    th = im.copy()
    th.thumbnail((THUMB_SIDE, THUMB_SIDE))
    th.save(dst, "JPEG", quality=72, optimize=True)
    return {"t": tid(rel), "w": w, "h": h, "c": cols, "sw": sw, "tone": tone}


def cmd_prepare(a):
    root = Path(a.root)
    paths, _ = L.load_index(root)
    d = L.index_dir(root)
    thumbs_dir = root / L.DB_DIR / THUMBS
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    vis = L.load_json(d / VISUAL, {})
    if a.recolor:  # recompute colours from the saved thumbnails (fast)
        for p, rec in vis.items():
            with Image.open(thumbs_dir / (rec["t"] + ".jpg")) as im:
                rec["c"], rec["sw"], rec["tone"] = analyse_colors(im.convert("RGB"))
        save_json_retry(d / VISUAL, vis)
        print(f"Recoloured {len(vis)} images")
        return
    todo = [p for p in paths if p not in vis or not (thumbs_dir / (tid(p) + ".jpg")).exists()]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(paths)} indexed images, {len(todo)} to prepare", flush=True)
    done = failed = 0
    t0 = time.time()

    def work(p):
        try:
            return p, process_one(str(root), p, thumbs_dir), None
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the run
            return p, None, str(e)

    with ThreadPoolExecutor(a.workers) as ex:
        for p, rec, err in ex.map(work, todo):
            if rec:
                vis[p] = rec
                done += 1
            else:
                failed += 1
                print(f"  skip {p}: {err}", flush=True)
            if (done + failed) % 500 == 0:
                save_json_retry(d / VISUAL, vis)
                print(f"  {done + failed}/{len(todo)}  {(done + failed) / (time.time() - t0):.0f} img/s", flush=True)
    save_json_retry(d / VISUAL, vis)
    print(f"Prepared {done}, failed {failed} -> {d / VISUAL}; thumbnails in {thumbs_dir}")


# ------------------------------------------------------------------- concepts

def concept_scores(emb, embedder, concepts):
    """Score matrix [images x concepts] using a prompt ensemble per concept."""
    labels, mats = [], []
    for group, g in concepts["groups"].items():
        for label, prompt in g["labels"].items():
            prompts = prompt if isinstance(prompt, list) else [prompt]
            vecs = embedder.texts(prompts)
            v = vecs.mean(axis=0)
            mats.append(v / np.linalg.norm(v))
            labels.append((group, label))
    T = np.stack(mats).astype(np.float32)
    return labels, emb.astype(np.float32) @ T.T


def cmd_concepts(a):
    root = Path(a.root)
    paths, emb = L.load_index(root)
    concepts = L.load_json(a.vocab, None)
    if not concepts:
        sys.exit(f"Could not read {a.vocab}")
    embedder = L.Embedder(a.model, a.pretrained)
    labels, S = concept_scores(emb, embedder, concepts)
    out = {p: [] for p in paths}
    # Standardise each concept across the library so scores are comparable, then
    # let each image keep only the few concepts it matches best within a group.
    Z = (S - S.mean(axis=0)) / (S.std(axis=0) + 1e-9)
    report = {}
    for group, g in concepts["groups"].items():
        cols = [j for j, (gg, _) in enumerate(labels) if gg == group]
        zmin, mx = g.get("zmin", 2.5), g.get("max", 2)
        sub = Z[:, cols]
        for r in range(len(paths)):
            for jj in np.argsort(-sub[r])[:mx]:
                lab = labels[cols[jj]][1]
                zm = g.get("zmins", {}).get(lab, zmin)
                if sub[r, jj] >= zm:
                    out[paths[r]].append([group, lab, round(float(S[r, cols[jj]]), 4)])
                    report[(group, lab)] = report.get((group, lab), 0) + 1
    save_json_retry(L.index_dir(root) / CONCEPTS_OUT, out)
    untagged = sum(1 for v in out.values() if not v)
    print(f"{len(labels)} concepts; {untagged} of {len(paths)} images have none")
    for (g, lb), n in sorted(report.items()):
        print(f"  {g:9s} {lb:28s} {n}")
    for g, lb in labels:
        if (g, lb) not in report:
            print(f"  {g:9s} {lb:28s} 0")



# --------------------------------------------------------------------- hashtags

HASHTAGS_FILE = Path(__file__).with_name("design_hashtags.json")
HASHTAGS_OUT = "hashtags.json"


def facet_probs(embedder, e, g):
    """(labels, probability matrix [images x labels]) for one forced-choice facet."""
    labels = list(g["labels"])
    T = []
    for lb in labels:
        pr = g["labels"][lb]
        v = embedder.texts(pr if isinstance(pr, list) else [pr]).mean(axis=0)
        T.append(v / np.linalg.norm(v))
    logits = embedder.scale * (e @ np.stack(T).astype(np.float32).T) / g.get("temp", 1.0)
    if g.get("debias", True):
        logits = logits - logits.mean(axis=0, keepdims=True)
    logits -= logits.max(axis=1, keepdims=True)
    prob = np.exp(logits)
    prob /= prob.sum(axis=1, keepdims=True)
    return labels, prob


def cmd_hashtags(a):
    """Forced-choice facets (medium / shape / style): every image gets a best guess."""
    root = Path(a.root)
    paths, emb = L.load_index(root)
    cfg = L.load_json(a.vocab, None)
    if not cfg:
        sys.exit(f"Could not read {a.vocab}")
    embedder = L.Embedder(a.model, a.pretrained)
    e = emb.astype(np.float32)
    out = {p: {} for p in paths}
    # learned tags (train_probe.py) replace CLIP's zero-shot guess for the facets it beat it on;
    # the user's own labels override everything for the images they labelled
    probe = L.load_json(L.index_dir(root) / "probe.json", {})
    user = L.load_json(L.index_dir(root) / "user_labels.json", {})
    for facet, g in cfg["facets"].items():
        labels, prob = facet_probs(embedder, e, g)
        mx, ratio = g.get("max", 2), g.get("second_ratio", 0.5)
        hints = cfg.get("folder_hints", {})
        for i, p in enumerate(paths):
            order = np.argsort(-prob[i])[:mx]
            keep = [order[0]] + [j for j in order[1:] if prob[i, j] >= ratio * prob[i, order[0]]]
            tags = [[labels[j], round(float(prob[i, j]), 3), "c"] for j in keep]
            if facet in probe.get(p, {}):
                tags = [list(t) for t in probe[p][facet]]
            top = p.split("/", 1)[0] if "/" in p else None
            fh = [l for l in hints.get(top, {}).get(facet, []) if l in labels]
            if fh:  # folder name is ground truth; CLIP only fills what is left
                rest = [t for t in tags if t[0] not in fh]
                tags = [[l, 1.0, "f"] for l in fh] + rest
                tags = tags[: max(mx, len(fh))]
            mine = user.get(p, {}).get(facet)
            if mine:  # your own label is the truth ("none" = you said it has none)
                tags = [[lb, 1.0, "u"] for lb in mine if lb != "none"]
            out[p][facet] = tags
    for p in paths:  # shapes are not a CLIP facet; they only come from you or the learned probe
        sh = user.get(p, {}).get("shape")
        if sh:
            out[p]["shape"] = [[lb, 1.0, "u"] for lb in sh if lb != "none"]
        elif "shape" in probe.get(p, {}):
            out[p]["shape"] = [list(t) for t in probe[p]["shape"]]
    save_json_retry(L.index_dir(root) / HASHTAGS_OUT, out)
    for facet in cfg["facets"]:
        cnt = {}
        for p in paths:
            for lb, *_ in out[p][facet]:
                cnt[lb] = cnt.get(lb, 0) + 1
        top = sorted(cnt.items(), key=lambda kv: -kv[1])
        print(f"{facet}: " + ", ".join(f"{k} {v}" for k, v in top[:12]) + (" ..." if len(top) > 12 else ""))
    print(f"Wrote {L.index_dir(root) / HASHTAGS_OUT}")


# ----------------------------------------------------------------------- build

def load_descriptions(root):
    out = {}
    for f in sorted(L.index_dir(root).glob("desc_[0-9]*.json")):
        for r in L.load_json(f, []):
            if isinstance(r, dict) and r.get("path"):
                out[r["path"]] = r
    return out


def neighbors(emb, k=NEIGHBORS):
    e = emb.astype(np.float32)
    out = np.zeros((len(e), k), dtype=np.int32)
    for s in range(0, len(e), 1024):
        sim = e[s:s + 1024] @ e.T
        for r in range(sim.shape[0]):
            sim[r, s + r] = -9
        out[s:s + 1024] = np.argpartition(-sim, k, axis=1)[:, :k]
        rows = np.arange(sim.shape[0])[:, None]
        order = np.argsort(-sim[rows, out[s:s + 1024]], axis=1)
        out[s:s + 1024] = out[s:s + 1024][rows, order]
    return out


def cmd_build(a):
    root = Path(a.root)
    paths, emb = L.load_index(root)
    d = L.index_dir(root)
    vis = L.load_json(d / VISUAL, {})
    con = L.load_json(d / CONCEPTS_OUT, {})
    desc = load_descriptions(root)
    hts = L.load_json(d / HASHTAGS_OUT, {})
    if not vis:
        print("No thumbnails yet - run `prepare` first (the page works without them, but slowly).")
    nb = neighbors(emb)
    concept_ids, concept_groups = {}, []
    for p in paths:
        for g, lb, _ in con.get(p, []):
            if (g, lb) not in concept_ids:
                concept_ids[(g, lb)] = len(concept_ids)
    names = [None] * len(concept_ids)
    for (g, lb), i in concept_ids.items():
        names[i] = [g, lb]
    recs = []
    for i, p in enumerate(paths):
        v = vis.get(p, {})
        r = {"p": p, "t": v.get("t", ""), "w": v.get("w", 0), "hh": v.get("h", 0),
             "k": [concept_ids[(g, lb)] for g, lb, _ in con.get(p, [])],
             "c": v.get("c", []), "sw": v.get("sw", []), "tone": v.get("tone", []),
             "n": nb[i].tolist()}
        h = dict(hts.get(p, {}))
        # shapes come from the threshold-based motif concepts (forced choice was
        # wrong too often for shapes), so an image may honestly have none
        # (a facet the learned probe or the user covered wins over the concepts)
        if "shape" not in h:
            h["shape"] = [[names[ci][1], 1.0, "z"] for ci in r["k"] if names[ci][0] == "motif"]
        r["h"] = h
        ds = desc.get(p)
        if ds:
            r["d"] = {k: ds.get(k) for k in ("type", "subject", "keywords", "visible_text",
                                              "designer_or_source", "mood", "technique") if ds.get(k)}
            if ds.get("source_site"):
                r["d"]["site"] = ds["source_site"]
        recs.append(r)
    tpl = TEMPLATE_FILE.read_text(encoding="utf-8")
    blob = json.dumps({"records": recs, "concepts": names, "name": root.name}, ensure_ascii=False,
                      separators=(",", ":")).replace("</", "<\\/")
    page = tpl.replace("__DATA__", blob).replace("__COUNT__", str(len(recs)))
    out = root / "design_wiki.html"
    out.write_text(page, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB): {len(recs)} images, "
          f"{len(names)} concepts, {sum(1 for r in recs if 'd' in r)} described")
    return out


# ----------------------------------------------------------------------- serve

def cmd_serve(a):
    import http.server
    import socketserver

    root = Path(a.root)
    paths, emb = L.load_index(root)
    emb = emb.astype(np.float32)
    idx = {p: i for i, p in enumerate(paths)}
    embedder = L.Embedder(a.model, a.pretrained)
    lock = threading.Lock()

    def ranked(query, n):
        with lock:
            q = embedder.query(query)
        sc = emb @ q
        top = np.argsort(-sc)[:n]
        return [{"i": int(i), "s": round(float(sc[i]), 4)} for i in top]

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kw):
            super().__init__(*args, directory=str(root), **kw)

        def log_message(self, *args):
            pass

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/api/search":
                q = parse_qs(u.query)
                text = (q.get("q") or [""])[0].strip()
                n = int((q.get("n") or ["400"])[0])
                body = json.dumps(ranked(text, n) if text else []).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            return super().do_GET()

    class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = S(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{a.port}/design_wiki.html"
    print(f"Serving {root} at {url}  (Ctrl+C to stop)", flush=True)
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


# ------------------------------------------------------------------------ main

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Browsable wiki for an image library (local, no API).")
    ap.add_argument("--model", default=L.DEFAULT_MODEL)
    ap.add_argument("--pretrained", default=L.DEFAULT_PRETRAINED)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="thumbnails and pixel colours")
    p.add_argument("root")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--recolor", action="store_true", help="recompute colours from existing thumbnails")
    p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("concepts", help="tag images from design_concepts.json")
    p.add_argument("root")
    p.add_argument("--vocab", default=str(CONCEPTS_FILE))
    p.set_defaults(fn=cmd_concepts)
    p = sub.add_parser("hashtags", help="forced-choice medium / shape / style hashtags")
    p.add_argument("root")
    p.add_argument("--vocab", default=str(HASHTAGS_FILE))
    p.set_defaults(fn=cmd_hashtags)
    p = sub.add_parser("build", help="write design_wiki.html")
    p.add_argument("root")
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("serve", help="serve the wiki with live CLIP text search")
    p.add_argument("root")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true")
    p.set_defaults(fn=cmd_serve)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

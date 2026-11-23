#!/usr/bin/env python3
"""local_describe.py - structured design descriptions from a local vision model.

One short JSON record per image (type, subject, motifs, style, technique,
palette, mood, keywords, readable text, credited designer), written by
Qwen2.5-VL on your own GPU: no API, no tokens. Builds on local_index.py's
folder discovery and CLIP index; results go to
<library>/_database/clip_index/desc_*.json (+ describe.csv).

  python local_describe.py "D:\\Dropbox\\! REF\\Design" --sample 76
  python local_describe.py "D:\\Dropbox\\! REF\\Design" --priority spiral --limit 24
  python local_describe.py "D:\\Dropbox\\! REF\\Design"            # everything left

Chunked and resumable by path: stop any time and re-run. Originals are only read.
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import local_index as L

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
TECHNIQUES = [
    "3d-render", "flat-vector", "hand-drawn", "photo-collage", "photography",
    "screenprint-risograph", "gradient", "neon-glow", "monochrome", "grainy-texture",
    "glitch-distortion", "halftone", "line-art", "type-only", "mixed-media", "digital-painting",
]


def vocab_lists(vocab_path=L.VOCAB_FILE):
    v = L.load_json(vocab_path, {})["groups"]
    return {k: list(v[k]["labels"]) for k in ("type", "motif", "style")} | {"technique": TECHNIQUES}


def source_hint(rel):
    """Folder name and, when the filename starts with a site, that site."""
    parts = rel.split("/")
    folder = parts[0] if len(parts) > 1 else ""
    name = parts[-1]
    m = re.match(r"^([a-z0-9][a-z0-9.-]*\.[a-z]{2,})\s", name, re.I)
    return folder, (m.group(1) if m else None)


def build_prompt(rel, voc):
    folder, site = source_hint(rel)
    hint = f'folder "{folder}"' if folder else "no folder"
    if site:
        hint += f', saved from site "{site}"'
    return (
        "You are cataloguing a graphic-design reference library. Look at the image and reply with ONE "
        "JSON object and nothing else, with exactly these keys:\n"
        f'- "type": one of {sorted(voc["type"])}\n'
        '- "subject": what is shown, max 15 words\n'
        f'- "motifs": list of 0-3 from {sorted(voc["motif"])}. Be strict: list a motif only if it is a main '
        'visual idea of the image; [] is a normal answer. "spiral" means a line or band that winds around a '
        'centre (coil, nautilus, vinyl groove, helix seen end-on). Rings that close on themselves are '
        '"concentric-circles", not "spiral". Flowing curves with no centre are "wavy-lines" or "vortex-swirl".\n'
        f'- "style": list of 0-2 from {sorted(voc["style"])}, ONLY for a distinctive style; [] for most images. '
        '"minimalist" only for very sparse layouts.\n'
        f'- "technique": list of 0-2 from {sorted(voc["technique"])}\n'
        '- "palette": list of up to 4 plain colour names\n'
        '- "mood": list of up to 3 single words\n'
        '- "keywords": 6 to 12 lowercase search keywords (objects, themes, genre, layout), not repeating other fields\n'
        '- "visible_text": the main legible words in the image, max 20 words, "" if none\n'
        '- "designer_or_source": a designer or studio ONLY if the name is written on the image or the folder is '
        'named after them; a website is NOT a designer; otherwise null\n'
        f"Hint from the file location (may be wrong or irrelevant): {hint}."
    )


def _as_list(v):
    if v is None or v == "":
        return []
    return [str(x).strip() for x in v] if isinstance(v, list) else [str(v).strip()]


def clean_record(raw, voc):
    """Parse model text into a validated record, or raise ValueError."""
    s = raw.strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b < a:
        raise ValueError("no JSON object")
    obj = json.loads(s[a: b + 1])
    if not isinstance(obj, dict):
        raise ValueError("not an object")

    def pick(key, allowed, mx):
        got = [x.lower().replace(" ", "-") for x in _as_list(obj.get(key))]
        return [x for x in dict.fromkeys(got) if x in allowed][:mx]

    t = pick("type", voc["type"], 1)
    rec = {
        "type": t[0] if t else None,
        "subject": str(obj.get("subject") or "").strip()[:160],
        "motifs": pick("motifs", voc["motif"], 3),
        "style": pick("style", voc["style"], 2),
        "technique": pick("technique", voc["technique"], 2),
        "palette": [x.lower() for x in _as_list(obj.get("palette"))][:4],
        "mood": [x.lower() for x in _as_list(obj.get("mood"))][:3],
        "keywords": list(dict.fromkeys(x.lower() for x in _as_list(obj.get("keywords"))))[:12],
        "visible_text": str(obj.get("visible_text") or "").strip()[:200],
        "designer_or_source": (str(obj["designer_or_source"]).strip()[:80]
                               if obj.get("designer_or_source") not in (None, "", "null", "None") else None),
    }
    if not rec["subject"] and not rec["keywords"]:
        raise ValueError("empty record")
    return rec


class Describer:
    def __init__(self, model_id=MODEL_ID, max_pixels=512 * 28 * 28):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        print(f"Loading {model_id} ...", flush=True)
        self.proc = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 28 * 28, max_pixels=max_pixels)
        self.proc.tokenizer.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda").eval()

    def run(self, images, prompts, max_new_tokens=420, sample=False):
        texts = []
        for p in prompts:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
            texts.append(self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        inputs = self.proc(text=texts, images=images, padding=True, return_tensors="pt").to(self.model.device)
        kw = {"do_sample": True, "temperature": 0.6, "top_p": 0.9} if sample else {"do_sample": False}
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, **kw)
        return self.proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)


# ------------------------------------------------------------------- storage

def shard_files(d):
    return sorted(Path(d).glob("desc_[0-9]*.json"))  # not desc_failed.json


def load_descriptions(root):
    out = {}
    for s in shard_files(L.index_dir(root)):
        try:
            for r in L.load_json(s, []):
                out[r["path"]] = r
        except Exception as e:
            print(f"warning: skipping unreadable shard {s.name}: {e}", file=sys.stderr)
    return out


def save_shard(d, records):
    tmp = Path(d) / "wip_desc.json"
    L.save_json(tmp, records)
    final = Path(d) / f"desc_{int(time.time() * 1000)}.json"
    for attempt in range(40):  # Dropbox may briefly lock the new file
        try:
            os.replace(tmp, final)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.5)


def write_csv(d, recs):
    cols = ["path", "type", "subject", "motifs", "style", "technique", "palette", "mood",
            "keywords", "visible_text", "designer_or_source", "source_site"]
    with open(Path(d) / "describe.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for p in sorted(recs):
            r = recs[p]
            w.writerow([p] + ["; ".join(r[c]) if isinstance(r.get(c), list) else (r.get(c) or "") for c in cols[1:]])


# ---------------------------------------------------------------------- main

def stratified(paths, n, seed):
    rng = random.Random(seed)
    groups = {}
    for p in paths:
        groups.setdefault(p.split("/")[0] if "/" in p else "(top level)", []).append(p)
    for g in groups.values():
        rng.shuffle(g)
    out, keys = [], sorted(groups)
    while len(out) < n and any(groups.values()):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out



PLAN_NAME = "caption_plan.txt"


def plan_path(root):
    return Path(root) / L.DB_DIR / PLAN_NAME


def read_plan(root):
    """Ordered folder prefixes from caption_plan.txt ('#' starts a comment)."""
    f = plan_path(root)
    if not f.exists():
        return None
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip().replace("\\", "/").strip("/")
        if line:
            out.append(line)
    return out


def plan_index(rel, plan):
    """Position of the first plan entry that contains this image, or None."""
    for i, e in enumerate(plan):
        if e == "(root)":
            if "/" not in rel:
                return i
        elif rel.startswith(e + "/"):
            return i
    return None


def write_plan_template(root, found):
    counts = {}
    for p in found:
        top = p.split("/", 1)[0] if "/" in p else "(root)"
        counts[top] = counts.get(top, 0) + 1
    lines = ["# Caption priority: one folder per line, most important FIRST.",
             "# Reorder lines freely. Delete a line (or put # in front) to skip that folder.",
             "# A sub-folder such as  Posters/Posters 2025  is allowed and wins over its parent if listed higher.",
             "# Run:  local_describe.py ROOT --minutes 30      (works down this list, resumable)",
             "# Stop early any time: Ctrl+C, or create an empty file named STOP_CAPTIONS in _database.",
             ""]
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"{name:45s} # {n} images")
    plan_path(root).write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    return plan_path(root)


def print_status(root, found, done, failed, plan, secs_per_img):
    rows = {}
    for p in found:
        i = plan_index(p, plan) if plan else None
        k = plan[i] if i is not None else None
        r = rows.setdefault(k, [0, 0, 0])
        r[0] += 1
        r[1] += p in done
        r[2] += p in failed
    tot_left = 0
    print(f"{'#':>2}  {'folder':44s} {'images':>7s} {'done':>6s} {'left':>6s}  est. time left")
    order = [(i, e) for i, e in enumerate(plan or [])]
    for i, e in order:
        t, dn, fl = rows.get(e, [0, 0, 0])
        left = t - dn - fl
        tot_left += left
        print(f"{i + 1:>2}  {e[:44]:44s} {t:>7d} {dn:>6d} {left:>6d}  {left * secs_per_img / 3600:5.1f} h")
    if None in rows:
        t, dn, fl = rows[None]
        print(f"    {'(not in plan - will be skipped)':44s} {t:>7d} {dn:>6d} {t - dn - fl:>6d}")
    print(f"Planned work left: {tot_left} images, about {tot_left * secs_per_img / 3600:.1f} h at {secs_per_img:.1f} s/img")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Local vision-model descriptions for an image folder.")
    ap.add_argument("root")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--sample", type=int, help="describe N images spread evenly across top-level folders")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--priority", help="do the images most like this text first (needs the CLIP index)")
    ap.add_argument("--limit", type=int, default=0, help="stop after N new images")
    ap.add_argument("--folder", help="only this sub-folder")
    ap.add_argument("--chunk", type=int, default=32, help="images per saved shard")
    ap.add_argument("--batch", type=int, default=4, help="images per GPU batch")
    ap.add_argument("--max-pixels", type=int, default=512, help="image budget in 28x28 tiles")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--plan", help=f"priority file (default <library>/_database/{PLAN_NAME})")
    ap.add_argument("--init-plan", action="store_true", help="write a priority template listing every folder, then exit")
    ap.add_argument("--status", action="store_true", help="show progress per planned folder, then exit")
    ap.add_argument("--minutes", type=float, default=0, help="stop after about N minutes (finishes the current chunk)")
    ap.add_argument("--block", type=int, default=0, help="only work on the first N planned folders that still have work")
    a = ap.parse_args()

    root = Path(a.root)
    d = L.index_dir(root)
    done = set(load_descriptions(root))
    failed = L.load_json(d / "desc_failed.json", {})
    voc = vocab_lists()
    found = L.discover(root, recurse=True)
    todo = [p for p in found if p not in done and p not in failed]
    if a.init_plan:
        print(f"Priority template written: {write_plan_template(root, found)}")
        return
    plan = None
    if a.plan or (not a.folder and not a.sample and not a.priority and plan_path(root).exists()):
        if a.plan:
            plan_path_override = Path(a.plan)
            plan = [l.split("#", 1)[0].strip().replace("\\", "/").strip("/")
                    for l in plan_path_override.read_text(encoding="utf-8").splitlines()]
            plan = [l for l in plan if l]
        else:
            plan = read_plan(root)
    stats = L.load_json(d / "caption_stats.json", {})
    spi = stats.get("secs_per_img", 3.5)
    if a.status:
        if not plan:
            sys.exit(f"No plan yet - run with --init-plan, then edit {plan_path(root)}")
        print_status(root, found, done, failed, plan, spi)
        return
    if plan and not (a.folder or a.sample or a.priority):
        keyed = [(plan_index(p, plan), p) for p in todo]
        keyed = [(i, p) for i, p in keyed if i is not None]
        if a.block:
            first = sorted({i for i, _ in keyed})[: a.block]
            keyed = [(i, p) for i, p in keyed if i in first]
        keyed.sort(key=lambda t: t[0])  # stable: keeps path order inside each folder
        todo = [p for _, p in keyed]
        print(f"Following the priority plan ({len(plan)} entries).", flush=True)
    if a.folder:
        pre = a.folder.replace("\\", "/").strip("/") + "/"
        todo = [p for p in todo if p.startswith(pre)]
    if a.sample:
        todo = stratified(todo, a.sample, a.seed)
    elif a.priority:
        paths, emb = L.load_index(root)
        e = L.Embedder(L.DEFAULT_MODEL, L.DEFAULT_PRETRAINED)
        score = dict(zip(paths, emb @ e.query(a.priority)))
        del e
        todo.sort(key=lambda p: -score.get(p, -9))
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(found)} images, {len(done)} described, {len(failed)} failed, {len(todo)} to do.", flush=True)
    if not todo:
        return

    dsc = Describer(a.model, a.max_pixels * 28 * 28)
    torch = dsc.torch

    def prep(rel):
        try:
            im = L.load_image(os.path.join(root, rel))
            im.thumbnail((1024, 1024))
            return rel, im, None
        except Exception as e:
            return rel, None, f"{type(e).__name__}: {e}"[:200]

    t0, n_done, n_ok = time.time(), 0, 0
    stop_file = Path(root) / L.DB_DIR / "STOP_CAPTIONS"
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for start in range(0, len(todo), a.chunk):
            if stop_file.exists():
                stop_file.unlink()
                print("STOP_CAPTIONS found - stopping cleanly.", flush=True)
                break
            if a.minutes and time.time() - t0 > a.minutes * 60:
                print(f"Time budget of {a.minutes:g} min used - stopping cleanly.", flush=True)
                break
            chunk = todo[start: start + a.chunk]
            loaded = list(ex.map(prep, chunk))
            for rel, im, err in loaded:
                if err:
                    failed[rel] = err
            good = [(rel, im) for rel, im, err in loaded if im is not None]
            records = []
            for i in range(0, len(good), a.batch):
                part = good[i: i + a.batch]
                prompts = [build_prompt(rel, voc) for rel, _ in part]
                try:
                    texts = dsc.run([im for _, im in part], prompts)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    texts = [None] * len(part)
                for (rel, im), prompt, txt in zip(part, prompts, texts):
                    rec = None
                    for attempt in range(2):  # second try samples, in case greedy output was malformed
                        try:
                            if txt is None:
                                txt = dsc.run([im], [prompt], sample=attempt > 0)[0]
                            rec = clean_record(txt, voc)
                            break
                        except Exception as e:
                            err = f"{type(e).__name__}: {e}"[:160]
                            txt = None
                    if rec:
                        rec.update(path=rel, model=a.model, source_site=source_hint(rel)[1])
                        records.append(rec)
                    else:
                        failed[rel] = err
            if records:
                save_shard(d, records)
            L.save_json(d / "desc_failed.json", failed)
            n_done += len(chunk)
            n_ok += len(records)
            rate = n_done / (time.time() - t0)
            vram = torch.cuda.max_memory_allocated() / 2**30
            print(f"  {n_done}/{len(todo)}  ok {n_ok}  {rate:.2f} img/s ({1 / rate:.1f} s/img)  "
                  f"ETA {(len(todo) - n_done) / rate / 60:.1f} min  peak VRAM {vram:.1f} GB  failed {len(failed)}", flush=True)
    if n_done >= 64:
        L.save_json(d / "caption_stats.json", {"secs_per_img": round((time.time() - t0) / n_done, 2)})
    write_csv(d, load_descriptions(root))
    print(f"Stopped after {n_done} images. Records in {d}. Re-run the same command to continue.")


if __name__ == "__main__":
    main()

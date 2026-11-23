#!/usr/bin/env python3
"""make_quiz.py - blind A/B/C/D labelling quizzes to calibrate the search and tags.

Writes ONE self-contained HTML page next to the library's _database (images are
referenced by relative path, so open it from that folder). Pages show no scores
or model guesses. Answers autosave in the browser and export as JSON.

Suites:
  spiral  40 images spread across the CLIP ranking for a concept (default "spiral"),
          plus a few the vision model claimed but CLIP ranks low.
  extras  three sections: spiral RECALL (images found by other phrasings, which a
          plain "spiral" search may rank low), design TYPE and STYLE (options are
          the candidates the CLIP tags and the vision model proposed, shuffled).
  scorer  40 unseen images drawn from the top of a ridge scorer trained on every
          finished spiral quiz's labels; compares its precision with plain search.
Every question also has an optional free-text note (exported as "note").
An existing page is never overwritten without --force.

  python make_quiz.py "D:\\Dropbox\\! REF\\Design" --suite spiral
  python make_quiz.py "D:\\Dropbox\\! REF\\Design" --suite extras
"""

import argparse
import json
import random
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np

import local_index as L

SPIRAL_OPTS = [
    {"k": "A", "title": "True spiral",
     "desc": "A line or band that winds around a centre: coil, nautilus, vinyl groove, staircase seen from above."},
    {"k": "B", "title": "Concentric rings",
     "desc": "Circles inside circles that close on themselves: ripples, targets, tree rings."},
    {"k": "C", "title": "Swirl / flowing curves",
     "desc": "Vortex or whirl feeling, flowing curves, but no clear winding line."},
    {"k": "D", "title": "Not a spiral",
     "desc": "None of these is a main idea of the image."},
]
SPIRAL_Q = "Which best describes this image\u2019s relation to \u201cspiral\u201d?"
# (rank from, rank to, how many): spans clear hits to the doubtful tail
BANDS = [(0, 40, 12), (40, 150, 10), (150, 400, 8), (400, 1500, 6)]
ALT_QUERIES = ["a coil", "a helix", "a whirlpool vortex", "swirling curves", "a nautilus shell",
               "a spiral staircase seen from above", "a vinyl record", "a spiral galaxy",
               "a hypnotic spiral pattern", "a rotating radial pattern"]

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#161616;--panel:#232323;--fg:#ededed;--muted:#a0a0a0;--accent:#f2c14e;--line:#3b3b3b;--ok:#6fcf97}
@media (prefers-color-scheme:light){:root{--bg:#f4f2ee;--panel:#fff;--fg:#1c1c1c;--muted:#666;--accent:#b4570d;--line:#d6d2ca;--ok:#2d7a4f}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
header{padding:12px 16px 0;max-width:980px;margin:0 auto}
h1{font-size:15px;margin:0 0 8px;font-weight:600;letter-spacing:.02em}
.bar{height:4px;background:var(--line);border-radius:2px;overflow:hidden}
.bar i{display:block;height:100%;width:0;background:var(--accent);transition:width .2s}
.count{color:var(--muted);font-size:13px;margin:6px 0 0}
main{max-width:980px;margin:0 auto;padding:12px 16px 28px}
.stage{display:flex;align-items:center;justify-content:center;height:56vh;min-height:260px;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.stage img{max-width:100%;max-height:100%;object-fit:contain}
.sec{display:inline-block;font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--accent);margin-top:14px}
.q{margin:2px 0 8px;font-weight:600}
.opts{display:grid;grid-template-columns:1fr 1fr;gap:10px}
@media (max-width:620px){.opts{grid-template-columns:1fr}}
button.opt{display:flex;gap:12px;align-items:flex-start;text-align:left;padding:12px;background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:10px;font:inherit;cursor:pointer}
button.opt:hover,button.opt:focus-visible{border-color:var(--accent);outline:none}
button.opt.sel{border-color:var(--ok);box-shadow:inset 0 0 0 1px var(--ok)}
.chip{flex:none;width:30px;height:30px;border-radius:7px;background:var(--accent);color:#161616;font-weight:700;display:grid;place-items:center}
.opt b{display:block}.opt span.d{display:block;color:var(--muted);font-size:13px;margin-top:2px}
.nav{display:flex;gap:10px;margin-top:12px;align-items:center;flex-wrap:wrap}
.nav button{background:none;color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:8px 12px;font:inherit;cursor:pointer}
.nav button:hover{border-color:var(--accent)}
.hint{color:var(--muted);font-size:13px;margin-left:auto}
.done{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px}
.done table{border-collapse:collapse;margin:4px 0 14px}.done td{padding:3px 14px 3px 0}.done h3{margin:14px 0 2px;font-size:14px;color:var(--accent)}
.primary{background:var(--accent)!important;color:#161616!important;border-color:var(--accent)!important;font-weight:600}
.err{color:var(--muted);padding:20px;text-align:center}
.note{width:100%;margin-top:10px;padding:10px 12px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--fg);font:inherit}
.note:focus{outline:none;border-color:var(--accent)}
.note::placeholder{color:var(--muted)}
</style></head><body>
<header><h1>__TITLE__</h1><div class="bar"><i id="bar"></i></div><div class="count" id="count"></div></header>
<main id="main"></main>
<script>
const Q=__QUESTIONS__, QUIZ="__QID__", KEY="calquiz:"+QUIZ;
let ans={}, notes={}; try{ans=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
try{notes=JSON.parse(localStorage.getItem(KEY+":notes")||"{}")}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(ans));localStorage.setItem(KEY+":notes",JSON.stringify(notes))}catch(e){}};
let i=Math.max(0,Q.findIndex(q=>!(q.id in ans))); if(i<0)i=0;
const $=s=>document.querySelector(s), main=$("#main");
const answered=()=>Q.filter(q=>q.id in ans).length;
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const labelOf=(q,k)=>{if(k==="other")return"Other (see note)";const o=q.opts.find(o=>o.k===k);return o?o.title:null};
function render(){
  $("#bar").style.width=(100*answered()/Q.length)+"%";
  if(i>=Q.length){return finish()}
  const q=Q[i], cur=ans[q.id];
  $("#count").textContent="Image "+(i+1)+" of "+Q.length+"  \u00b7  "+answered()+" answered";
  main.innerHTML='<div class="stage"><img id="im" alt="" src="'+esc(q.src)+'"></div>'+
   '<div class="sec">'+esc(q.sec)+'</div><div class="q">'+esc(q.q)+'</div><div class="opts">'+q.opts.map(o=>
   '<button class="opt'+(cur===o.k?' sel':'')+'" data-k="'+o.k+'"><span class="chip">'+o.k+'</span><span><b>'+esc(o.title)+'</b><span class="d">'+esc(o.desc)+'</span></span></button>').join("")+
   '</div><input class="note" id="note" type="text" maxlength="300" autocomplete="off" placeholder="Not covered by the options? Type what it is (optional). Enter with no option chosen saves it as \u201cOther\u201d." value="'+esc(notes[q.id]||"")+'">'+
   '<div class="nav"><button id="back">&larr; Back</button><button id="skip">Skip (S)</button><button id="fin">Finish now</button>'+
   '<span class="hint">Keys: A B C D (or 1-4) \u00b7 S skip \u00b7 &larr; back \u00b7 Esc leaves the note box</span></div>';
  const nb=$("#note");
  nb.oninput=()=>{const t=nb.value.trim(); if(t)notes[q.id]=t; else delete notes[q.id]; save()};
  nb.onkeydown=e=>{
    if(e.key==="Escape"){nb.blur()}
    else if(e.key==="Enter"){e.preventDefault(); const t=nb.value.trim();
      if(!(q.id in ans)){ if(t){choose("other")} } else {i++;render()}}
  };
  $("#im").onerror=function(){this.replaceWith(Object.assign(document.createElement("div"),{className:"err",textContent:"Image not found. Open this page from the library\u2019s _database folder."}))};
  main.querySelectorAll(".opt").forEach(b=>b.onclick=()=>choose(b.dataset.k));
  $("#back").onclick=back; $("#skip").onclick=()=>choose("skip"); $("#fin").onclick=()=>{i=Q.length;render()};
  if(Q[i+1]){new Image().src=Q[i+1].src}
}
function choose(k){ if(i>=Q.length)return; ans[Q[i].id]=k; save(); i++; render(); }
function back(){ if(i>0){i--;render()} }
function finish(){
  $("#count").textContent=answered()+" of "+Q.length+" answered";
  const secs=[...new Set(Q.map(q=>q.sec))];
  const tables=secs.map(s=>{const c={};
    Q.filter(q=>q.sec===s&&q.id in ans).forEach(q=>{const k=ans[q.id];const l=k==="skip"?"(skipped)":(labelOf(q,k)||k);c[l]=(c[l]||0)+1});
    return '<h3>'+esc(s)+'</h3><table>'+Object.entries(c).map(([l,n])=>'<tr><td>'+esc(l)+'</td><td>'+n+'</td></tr>').join("")+'</table>'}).join("");
  main.innerHTML='<div class="done"><h2 style="margin-top:0">Done</h2>'+tables+
   '<div class="nav" style="margin-top:0"><button class="primary" id="dl">Download results.json</button><button id="cp">Copy to clipboard</button><button id="rv">Review answers</button><button id="rs">Start over</button></div>'+
   '<p class="hint" style="margin:12px 0 0">Save the file into this _database folder (or tell Claude where it went).</p></div>';
  const payload=()=>JSON.stringify({quiz:QUIZ,exported:new Date().toISOString(),answers:Q.filter(q=>q.id in ans||notes[q.id]).map(q=>({path:q.id,section:q.sec,choice:ans[q.id]||"skip",label:(ans[q.id]&&ans[q.id]!=="skip")?labelOf(q,ans[q.id]):null,note:notes[q.id]||""}))},null,1);
  $("#dl").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([payload()],{type:"application/json"}));a.download=QUIZ+"_results.json";a.click()};
  $("#cp").onclick=async()=>{try{await navigator.clipboard.writeText(payload());$("#cp").textContent="Copied"}catch(e){$("#cp").textContent="Copy failed - use Download"}};
  $("#rv").onclick=()=>{i=0;render()};
  $("#rs").onclick=()=>{if(confirm("Clear all answers?")){ans={};save();i=0;render()}};
}
addEventListener("keydown",e=>{
  if(e.ctrlKey||e.metaKey||e.altKey||i>=Q.length)return;
  if(e.target&&e.target.tagName==="INPUT")return; // typing a note
  const k=e.key.toLowerCase(), q=Q[i], idx="abcd".indexOf(k), n="1234".indexOf(k), pick=idx>=0?idx:n;
  if(pick>=0){if(q.opts[pick])choose(q.opts[pick].k)}
  else if(k==="s")choose("skip"); else if(k==="arrowleft"||k==="backspace"){e.preventDefault();back()}
});
render();
</script></body></html>
"""


def src_of(rel):
    return "../" + quote(rel, safe="/")


def write_page(root, qid, title, questions, key, out=None, force=False):
    html = (PAGE.replace("__TITLE__", title).replace("__QID__", qid)
            .replace("__QUESTIONS__", json.dumps(questions, ensure_ascii=False).replace("</", "<\\/")))
    out = Path(out) if out else Path(root) / L.DB_DIR / f"{qid}.html"
    if out.exists() and not force:
        sys.exit(f"{out} already exists (it may hold a finished quiz and its answer key). Use --force to overwrite.")
    out.write_text(html, encoding="utf-8")
    L.save_json(out.with_suffix(".key.json"), key)  # private answer key, not shown on the page
    print(f"{len(questions)} questions -> {out}")


# ------------------------------------------------------------------- suites

def suite_spiral(root, paths, emb, e, rng, query="spiral", probes_n=4):
    score = emb @ e.query(query)
    order = np.argsort(-score)
    rank = {paths[i]: r for r, i in enumerate(order)}
    picked = []
    for lo, hi, k in BANDS:
        picked += [paths[order[r]] for r in rng.sample(range(lo, min(hi, len(paths))), k)]
    probes = []
    try:
        import local_describe as D
        recs = D.load_descriptions(root)
        cand = [p for p, r in recs.items() if query in r["motifs"] and rank.get(p, 0) >= 400 and p not in picked]
        rng.shuffle(cand)
        probes = cand[:probes_n]
    except Exception as ex:  # descriptions are optional
        print(f"(no probes: {ex})")
    allp = picked + probes
    rng.shuffle(allp)
    sc = dict(zip(paths, score))
    qs = [{"id": p, "src": src_of(p), "sec": "Spiral calibration", "q": SPIRAL_Q, "opts": SPIRAL_OPTS} for p in allp]
    key = {p: {"clip_rank": int(rank[p]), "clip_score": float(sc[p]), "probe": p in probes} for p in allp}
    return qs, key


def suite_extras(root, paths, emb, e, rng, n_recall=24, n_type=18, n_style=18):
    import local_describe as D
    qs, key = [], {}
    seen = set()
    k1 = Path(root) / L.DB_DIR / "spiral_quiz.key.json"
    if k1.exists():
        seen = set(L.load_json(k1, {}))

    # --- 1. spiral recall: images found by OTHER phrasings, plus unseen top "spiral" hits
    pool = {}
    for q in ALT_QUERIES:
        s = emb @ e.query(q)
        n = 0
        for i in np.argsort(-s):
            if paths[i] not in seen and paths[i] not in pool:
                pool[paths[i]] = q
                n += 1
                if n == 10:
                    break
    s0 = emb @ e.query("spiral")
    top = [paths[i] for i in np.argsort(-s0)[:150] if paths[i] not in seen and paths[i] not in pool]
    rng.shuffle(top)
    extra = top[:4]
    alt = rng.sample(sorted(pool), min(n_recall - len(extra), len(pool)))
    rec_paths = alt + extra
    rng.shuffle(rec_paths)
    for p in rec_paths:
        qs.append({"id": p, "src": src_of(p), "sec": "Spiral recall", "q": SPIRAL_Q, "opts": SPIRAL_OPTS})
        key[p] = {"section": "Spiral recall", "found_by": pool.get(p, "spiral top-150")}

    # --- 2/3. type and style: pilot images, options = candidates the engines proposed
    vocab = L.load_json(L.VOCAB_FILE, {})["groups"]
    recs = D.load_descriptions(root)
    idx = {p: i for i, p in enumerate(paths)}
    avail = [p for p in recs if p in idx and p not in key]
    rng.shuffle(avail)

    def clip_order(group, p):
        labels = list(vocab[group]["labels"])
        text = e.texts([vocab[group]["labels"][k] for k in labels])
        return [labels[j] for j in np.argsort(-(emb[idx[p]] @ text.T))]

    def opts_for(cands, group, extra_none=False):
        merged = {}
        for lab, src in cands:
            merged.setdefault(lab, []).append(src)
        labs = list(merged)[: 3 if extra_none else 4]
        rng.shuffle(labs)
        rows = [{"title": l, "desc": vocab[group]["labels"][l].capitalize(), "src": merged[l]} for l in labs]
        if extra_none:
            rows.append({"title": "No distinct style", "desc": "Plain or ordinary; no recognisable named style.", "src": ["none"]})
        for k, r in zip("ABCD", rows):
            r["k"] = k
        return rows

    tp = avail[:n_type]
    for p in tp:
        co = clip_order("type", p)
        cands = [(recs[p]["type"], "vlm")] if recs[p]["type"] else []
        cands += [(l, f"clip#{r + 1}") for r, l in enumerate(co[:6])]
        rows = opts_for(cands, "type")
        qs.append({"id": p, "src": src_of(p), "sec": "Design type", "q": "Which type of design is this? Pick the best fit.",
                   "opts": [{k: r[k] for k in ("k", "title", "desc")} for r in rows]})
        key[p] = {"section": "Design type", "options": rows}
    sp = avail[n_type: n_type + n_style]
    for p in sp:
        co = clip_order("style", p)
        cands = [(s, "vlm") for s in recs[p]["style"]] + [(l, f"clip#{r + 1}") for r, l in enumerate(co[:6])]
        rows = opts_for(cands, "style", extra_none=True)
        qs.append({"id": p, "src": src_of(p), "sec": "Style", "q": "Which style word fits this best?",
                   "opts": [{k: r[k] for k in ("k", "title", "desc")} for r in rows]})
        key[p] = {"section": "Style", "options": rows}
    return qs, key


SPIRAL_SECTIONS = {None, "Spiral recall", "Spiral calibration", "Spiral scorer test"}


def collect_spiral_labels(root):
    """{path: letter} from every finished spiral quiz in _database (A-D only)."""
    out = {}
    for f in sorted((Path(root) / L.DB_DIR).glob("*_results.json")):
        for a in L.load_json(f, {}).get("answers", []):
            if a.get("section") in SPIRAL_SECTIONS and a.get("choice") in ("A", "B", "C", "D"):
                out[a["path"]] = a["choice"]
    return out


def fit_scorer(emb, idx, labels, lam=1.0):
    """Ridge scorer on CLIP embeddings: relevant = A/B/C. Returns scores for every image."""
    ps = list(labels)
    X = np.stack([emb[idx[p]] for p in ps])
    y = np.array([labels[p] in "ABC" for p in ps], float)
    mu = X.mean(0)
    A = X - mu
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y - y.mean()))
    return (emb - mu) @ w, len(ps), int(y.sum())


def suite_scorer(root, paths, emb, e, rng, bands=((0, 50, 20), (50, 150, 12), (150, 400, 8))):
    labels = collect_spiral_labels(root)
    idx = {p: i for i, p in enumerate(paths)}
    labels = {p: c for p, c in labels.items() if p in idx}
    score, n, npos = fit_scorer(emb, idx, labels)
    print(f"scorer trained on {n} labels ({npos} relevant)")
    clip = emb @ e.query("spiral")
    clip_rank = {paths[i]: r for r, i in enumerate(np.argsort(-clip))}
    order = [i for i in np.argsort(-score) if paths[i] not in labels]
    qs, key = [], {}
    chosen = []
    for lo, hi, k in bands:
        for r in rng.sample(range(lo, hi), k):
            chosen.append((order[r], r, f"{lo}-{hi}"))
    rng.shuffle(chosen)
    for i, r, band in chosen:
        p = paths[i]
        qs.append({"id": p, "src": src_of(p), "sec": "Spiral scorer test", "q": SPIRAL_Q, "opts": SPIRAL_OPTS})
        key[p] = {"scorer_rank_unseen": int(r), "band": band, "scorer_score": float(score[i]),
                  "clip_rank": int(clip_rank[p]), "trained_on": n}
    return qs, key


HT_QUESTIONS = {
    "style": ("Hashtag style", "Which style fits best?", 24),
    "medium": ("Hashtag medium", "What kind of thing is this?", 12),
    "shape": ("Hashtag shape", "Which describes the main shapes best?", 12),
}


def suite_hashtags(root, paths, emb, e, rng):
    """Blind test of the forced-choice hashtags: CLIP's top 3 per facet, shuffled, plus 'none fit'."""
    import local_wiki as W
    cfg = L.load_json(W.HASHTAGS_FILE, {})
    ht = L.load_json(L.index_dir(root) / W.HASHTAGS_OUT, {})
    e32 = emb.astype(np.float32)
    qs, key, used = [], {}, set()
    for facet, (sec, question, n) in HT_QUESTIONS.items():
        g = cfg["facets"][facet]
        labels, prob = W.facet_probs(e, e32, g)
        # only images whose tag came from CLIP, not from the folder name
        pool = [i for i, p in enumerate(paths) if p not in used and ht.get(p, {}).get(facet, [[0, 0, "c"]])[0][2] == "c"]
        for i in rng.sample(pool, n):
            p = paths[i]
            used.add(p)
            top = list(np.argsort(-prob[i])[:3])
            order = top[:]
            rng.shuffle(order)
            rows = []
            for k, j in zip("ABC", order):
                pr = g["labels"][labels[j]]
                rows.append({"k": k, "title": labels[j].replace("-", " "),
                             "desc": (pr[0] if isinstance(pr, list) else pr).capitalize(),
                             "label": labels[j], "clip_rank": top.index(j) + 1, "prob": round(float(prob[i, j]), 3)})
            rows.append({"k": "D", "title": "None of these fit", "desc": "Write what does fit in the note.", "label": None})
            qs.append({"id": p, "src": src_of(p), "sec": sec, "q": question,
                       "opts": [{k: r[k] for k in ("k", "title", "desc")} for r in rows]})
            key[p] = {"section": sec, "facet": facet, "options": rows}
    rng.shuffle(qs)
    return qs, key


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Build a blind calibration quiz page.")
    ap.add_argument("root")
    ap.add_argument("--suite", choices=["spiral", "extras", "scorer", "hashtags"], default="spiral")
    ap.add_argument("--force", action="store_true", help="overwrite an existing quiz page and key")
    ap.add_argument("--query", default="spiral", help="(spiral suite) concept to calibrate")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", help="output html")
    a = ap.parse_args()

    root = Path(a.root)
    paths, emb = L.load_index(root)
    e = L.Embedder(L.DEFAULT_MODEL, L.DEFAULT_PRETRAINED)
    rng = random.Random(a.seed)
    if a.suite == "spiral":
        qs, key = suite_spiral(root, paths, emb, e, rng, a.query)
        write_page(root, f"{a.query}_quiz", f"Calibration quiz: {a.query}", qs, key, a.out, a.force)
    elif a.suite == "extras":
        qs, key = suite_extras(root, paths, emb, e, rng)
        write_page(root, "extras_quiz", "Calibration quiz 2: spirals, type, style", qs, key, a.out, a.force)
    elif a.suite == "hashtags":
        qs, key = suite_hashtags(root, paths, emb, e, rng)
        write_page(root, "hashtags_quiz", "Calibration quiz 4: style, medium and shape hashtags", qs, key, a.out, a.force)
    else:
        qs, key = suite_scorer(root, paths, emb, e, rng)
        write_page(root, "scorer_quiz", "Calibration quiz 3: does the trained scorer help?", qs, key, a.out, a.force)


if __name__ == "__main__":
    main()

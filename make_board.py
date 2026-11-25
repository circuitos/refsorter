#!/usr/bin/env python3
"""make_board.py - a labelling board: you tag images with medium, style and main shapes.

Unlike the blind quizzes this is meant to be FAST and to produce training data. Each
board is a self-contained HTML page of a small batch (default 150 images, about 10-15
minutes). It shows one image at a time with the whole vocabulary as chips; you tick
what applies, press Enter, and the answers autosave in the browser. "Export results"
is always available, so you can stop whenever you like and continue later.

Keyboard flow (focus is always in the filter box):
  type part of a label, Enter     tick it (needs exactly one match, or an exact name)
  Enter with the box empty        save and go to the next image
  Shift+Enter                     skip this image
  Alt+P                           same labels as the previous image
  Alt+K                           toggle the keeper star
  Left arrow (box empty)          back

Batches are chosen to teach the most: "diverse" spreads over the CLIP clusters (images
of one kind sit next to each other so "same as previous" is useful); "uncertain" takes
the images the current tags are least sure about. Images already labelled or already in
another board are never offered again.

  python make_board.py "D:\\Dropbox\\! REF\\Design"                  # next board, diverse
  python make_board.py "D:\\Dropbox\\! REF\\Design" --n 200
  python make_board.py "D:\\Dropbox\\! REF\\Design" --strategy uncertain

Then train with train_probe.py once a results file is saved in _database.
"""

import argparse
import json
import random
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np

import local_index as L
import local_wiki as W

CONCEPTS_FILE = Path(__file__).with_name("design_concepts.json")
FACETS = [
    ("medium", "What is it?", "One or two. Leave empty if you are not sure."),
    ("style", "Style", "Up to two. Pick (none) if it has no distinct style."),
    ("shape", "Main shapes", "What shapes dominate? Pick (none) if there is no clear one."),
]


def taxonomy(root):
    """{facet: [{k: label, d: description}]} from the hashtag and concept files plus earlier custom labels."""
    cfg = L.load_json(W.HASHTAGS_FILE, {})
    con = L.load_json(CONCEPTS_FILE, {}).get("groups", {})

    def rows(labels):
        return [{"k": k, "d": (v[0] if isinstance(v, list) else v)} for k, v in labels.items()]

    tax = {"medium": rows(cfg["facets"]["medium"]["labels"]),
           "style": rows(cfg["facets"]["style"]["labels"]),
           "shape": rows(con["motif"]["labels"])}
    for f in glob_results(root):
        for facet, labs in (L.load_json(f, {}).get("custom_labels") or {}).items():
            have = {r["k"] for r in tax.get(facet, [])}
            for lb in labs:
                if facet in tax and lb not in have:
                    tax[facet].append({"k": lb, "d": "added by you"})
                    have.add(lb)
    return tax


def glob_results(root):
    return sorted((Path(root) / L.DB_DIR).glob("board_*_results.json"))


def used_paths(root, skip_id=None):
    """Paths already labelled or already sitting in some board (except the one being rebuilt)."""
    used = set()
    for f in glob_results(root):
        for a in L.load_json(f, {}).get("answers", []):
            used.add(a["path"])
    for f in sorted((Path(root) / L.DB_DIR).glob("board_*.key.json")):
        if skip_id and f.name == f"{skip_id}.key.json":
            continue
        used.update(L.load_json(f, {}).get("paths", []))
    return used


def kmeans(e, k, seed, iters=12):
    """Spherical k-means on unit vectors. Returns (centres, assignment)."""
    rng = np.random.default_rng(seed)
    C = e[rng.choice(len(e), k, replace=False)].copy()
    for _ in range(iters):
        a = np.argmax(e @ C.T, axis=1)
        for j in range(k):
            m = e[a == j]
            if len(m):
                v = m.mean(axis=0)
                C[j] = v / (np.linalg.norm(v) + 1e-9)
    return C, np.argmax(e @ C.T, axis=1)


def pick_diverse(e, pool, n, rng, seed):
    """One random member from each of n clusters over the pool; ordered so neighbours look alike."""
    pool = np.array(pool)
    k = min(n, len(pool))
    C, a = kmeans(e[pool], k, seed)
    chosen, centres = [], []
    for j in range(k):
        mem = pool[a == j]
        if len(mem):
            chosen.append(int(rng.choice(mem)))
            centres.append(C[j])
    # greedy nearest-neighbour tour over the cluster centres
    order, left = [0], set(range(1, len(chosen)))
    while left:
        last = centres[order[-1]]
        nxt = max(left, key=lambda j: float(last @ centres[j]))
        order.append(nxt)
        left.remove(nxt)
    return [chosen[j] for j in order]


def margins(root, paths):
    """Per-image confidence of the current style tag (small = unsure); falls back to 0.5."""
    ht = L.load_json(L.index_dir(root) / W.HASHTAGS_OUT, {})
    out = np.full(len(paths), 0.5)
    for i, p in enumerate(paths):
        t = ht.get(p, {}).get("style", [])
        if t and t[0][2] != "f":
            out[i] = t[0][1] - (t[1][1] if len(t) > 1 else 0.0)
    return out


def guesses(root, paths):
    ht = L.load_json(L.index_dir(root) / W.HASHTAGS_OUT, {})
    out = {}
    for p in paths:
        g = {}
        for f in ("medium", "style"):
            t = ht.get(p, {}).get(f, [])
            if t:
                g[f] = [t[0][0]]
        out[p] = g
    return out


# ----------------------------------------------------------------------- page

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#161616;--panel:#232323;--fg:#ededed;--muted:#a0a0a0;--accent:#f2c14e;--line:#3b3b3b;--ok:#6fcf97}
@media (prefers-color-scheme:light){:root{--bg:#f4f2ee;--panel:#fff;--fg:#1c1c1c;--muted:#666;--accent:#b4570d;--line:#d6d2ca;--ok:#2d7a4f}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;max-width:1280px;margin:0 auto;flex-wrap:wrap}
h1{font-size:15px;margin:0;font-weight:600}
.bar{flex:1;min-width:120px;height:4px;background:var(--line);border-radius:2px;overflow:hidden}
.bar i{display:block;height:100%;width:0;background:var(--accent);transition:width .2s}
.count{color:var(--muted);font-size:13px}
header button,.nav button{background:none;color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:6px 11px;font:inherit;font-size:13px;cursor:pointer}
header button:hover,.nav button:hover{border-color:var(--accent)}
label.pf{font-size:13px;color:var(--muted);display:flex;gap:5px;align-items:center}
main{max-width:1280px;margin:0 auto;padding:4px 16px 28px}
.wrap{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,1fr);gap:16px;align-items:start}
@media (max-width:900px){.wrap{grid-template-columns:1fr}}
.stage{position:sticky;top:8px;display:flex;align-items:center;justify-content:center;height:calc(100vh - 120px);min-height:280px;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
@media (max-width:900px){.stage{position:static;height:46vh}}
.stage img{max-width:100%;max-height:100%;object-fit:contain}
.fold{color:var(--muted);font-size:12px;margin:5px 2px 0;word-break:break-all}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
input.flt,input.note,input.add{width:100%;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg);font:inherit}
input.flt:focus,input.note:focus,input.add:focus{outline:none;border-color:var(--accent)}
.fm{color:var(--muted);font-size:12px;margin:3px 2px 8px;min-height:16px}
.grp h3{margin:10px 0 0;font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--accent)}
.grp .h{color:var(--muted);font-size:12px;margin:0 0 5px}
.chips{display:flex;flex-wrap:wrap;gap:5px}
.chip{border:1px solid var(--line);border-radius:999px;padding:3px 9px;font-size:13px;cursor:pointer;background:var(--bg);color:var(--fg);user-select:none}
.chip:hover{border-color:var(--accent)}
.chip.on{background:var(--accent);color:#161616;border-color:var(--accent);font-weight:600}
.chip.none{font-style:italic}
.chip.hid{display:none}
.chip.guess:not(.on){border-style:dashed}
input.add{width:110px;padding:2px 8px;font-size:13px;border-radius:999px}
.nav{display:flex;gap:8px;margin-top:12px;align-items:center;flex-wrap:wrap}
.panel .nav{position:sticky;bottom:0;background:var(--panel);padding:8px 0 2px;border-top:1px solid var(--line)}
.primary{background:var(--accent)!important;color:#161616!important;border-color:var(--accent)!important;font-weight:600}
.star.on{background:var(--accent);color:#161616;border-color:var(--accent)}
.hint{color:var(--muted);font-size:12px;margin-top:8px}
.done{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px;max-width:760px;margin:12px auto}
.done table{border-collapse:collapse;margin:4px 0 14px}.done td{padding:2px 14px 2px 0}.done h3{margin:14px 0 2px;font-size:14px;color:var(--accent)}
.err{color:var(--muted);padding:20px;text-align:center}
</style></head><body>
<header><h1>__TITLE__</h1><div class="bar"><i id="bar"></i></div><span class="count" id="count"></span>
<label class="pf" title="Start each image with the model's best guess ticked. Faster, but you will tend to accept it."><input type="checkbox" id="pf"> Pre-fill model guess</label>
<button id="exp">Export results</button></header>
<main id="main"></main>
<script>
const B=__BOARD__, KEY="board:"+B.id, Q=B.items;
const FAC=[["medium","What is it?","One or two. Leave empty if you are not sure."],["style","Style","Up to two. Pick (none) if it has no distinct style."],["shape","Main shapes","What shapes dominate? Pick (none) if there is no clear one."]];
let st={ans:{},custom:{medium:[],style:[],shape:[]},pf:false};
try{const s=JSON.parse(localStorage.getItem(KEY)||"null"); if(s)st=Object.assign(st,s)}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}};
const $=s=>document.querySelector(s), main=$("#main");
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const done=()=>Q.filter(q=>q.id in st.ans).length;
let i=Math.max(0,Q.findIndex(q=>!(q.id in st.ans))); if(i<0)i=Q.length;
let cur=null, t0=0, lastSaved=null;
$("#pf").checked=!!st.pf; $("#pf").onchange=e=>{st.pf=e.target.checked;save()};
const tax=f=>B.tax[f].concat((st.custom[f]||[]).filter(l=>!B.tax[f].some(r=>r.k===l)).map(l=>({k:l,d:"added by you"})));
function fresh(q){
  const c={medium:[],style:[],shape:[],keeper:false,note:"",skip:false,prefilled:false};
  if(st.pf&&q.guess){for(const f of ["medium","style"]){if(q.guess[f]){c[f]=q.guess[f].slice();c.prefilled=true}}}
  return c;
}
function render(){
  $("#bar").style.width=(100*done()/Q.length)+"%";
  $("#count").textContent=done()+" of "+Q.length+" done";
  if(i>=Q.length)return finish();
  const q=Q[i];
  cur=st.ans[q.id]?JSON.parse(JSON.stringify(st.ans[q.id])):fresh(q);
  t0=Date.now();
  main.innerHTML='<div class="wrap"><div><div class="stage"><a href="'+esc(q.src)+'" target="_blank" title="Open full size"><img id="im" alt="" src="'+esc(q.src)+'"></a></div><div class="fold">'+esc(q.folder)+'  \u00b7  image '+(i+1)+' of '+Q.length+'</div></div>'+
   '<div class="panel"><input class="flt" id="flt" type="text" autocomplete="off" placeholder="Type a label, Enter to tick it. Empty + Enter = next image.">'+
   '<div class="fm" id="fm"></div>'+
   FAC.map(([f,t,h])=>'<div class="grp" data-f="'+f+'"><h3>'+t+'</h3><div class="h">'+h+'</div><div class="chips" id="g-'+f+'"></div></div>').join("")+
   '<input class="note" id="note" type="text" maxlength="300" autocomplete="off" placeholder="Note (optional): what is it in your own words?" style="margin-top:12px">'+
   '<div class="nav"><button id="back">&larr; Back</button><button id="same" title="Alt+P">Same as previous</button><button id="star" class="star" title="Alt+K">\u2605 Keeper</button><button id="skip" title="Shift+Enter">Skip</button><button id="next" class="primary">Save &amp; next (Enter)</button></div>'+
   '<div class="hint">Enter with the box empty saves. Shift+Enter skips. Alt+P copies the last answer. Alt+K stars a keeper.</div></div></div>';
  FAC.forEach(([f])=>drawChips(f));
  $("#note").value=cur.note||"";
  $("#note").oninput=e=>{cur.note=e.target.value};
  $("#note").onkeydown=e=>{if(e.key==="Enter"){e.preventDefault();commit()} else if(e.key==="Escape")$("#flt").focus()};
  $("#im").onerror=function(){this.replaceWith(Object.assign(document.createElement("div"),{className:"err",textContent:"Image not found. Open this page from the library's _database folder."}))};
  $("#back").onclick=back; $("#same").onclick=same; $("#skip").onclick=skip; $("#next").onclick=commit;
  $("#star").onclick=star; $("#star").classList.toggle("on",cur.keeper);
  const fl=$("#flt"); fl.focus(); fl.oninput=filter; fl.onkeydown=fkey;
  for(const k of [1,2]){if(Q[i+k])new Image().src=Q[i+k].src}
}
function drawChips(f){
  const el=$("#g-"+f);
  const rows=(f==="medium"?[]:[{k:"none",d:"no distinct "+f}]).concat(tax(f));
  el.innerHTML=rows.map(r=>'<span class="chip'+(r.k==="none"?' none':'')+(cur[f].includes(r.k)?' on':'')+'" data-k="'+esc(r.k)+'" title="'+esc(r.d)+'">'+(r.k==="none"?'(none)':esc(r.k))+'</span>').join("")+
    '<input class="add" placeholder="+ add" data-f="'+f+'" maxlength="30">';
  el.querySelectorAll(".chip").forEach(c=>c.onclick=()=>{toggle(f,c.dataset.k);$("#flt").focus()});
  const ad=el.querySelector(".add");
  ad.onkeydown=e=>{if(e.key==="Enter"){e.preventDefault();const v=ad.value.trim().toLowerCase().replace(/\s+/g,"-");
      if(v){if(!tax(f).some(r=>r.k===v)){(st.custom[f]=st.custom[f]||[]).push(v);save()} cur[f]=cur[f].filter(x=>x!=="none"); if(!cur[f].includes(v))cur[f].push(v); drawChips(f)} $("#flt").focus()}
    else if(e.key==="Escape"){$("#flt").focus()}};
}
function toggle(f,k){
  const a=cur[f], n=a.indexOf(k);
  if(n>=0)a.splice(n,1);
  else{ if(k==="none"){cur[f]=["none"]} else {const z=a.indexOf("none"); if(z>=0)a.splice(z,1); a.push(k)} }
  drawChips(f);
}
function filter(){
  const v=$("#flt").value.trim().toLowerCase(); let n=0, last=null;
  document.querySelectorAll(".chip").forEach(c=>{const k=c.dataset.k; const hit=!v||(k!=="none"&&k.includes(v)); c.classList.toggle("hid",!hit); if(v&&hit){n++;last=c}});
  $("#fm").textContent=v?(n+" match"+(n===1?"":"es")+(n===1?" - Enter ticks it":"")):"";
}
function fkey(e){
  const fl=$("#flt"), v=fl.value.trim().toLowerCase();
  if(e.key==="Enter"){
    e.preventDefault();
    if(e.shiftKey){skip();return}
    if(!v){commit();return}
    const vis=[...document.querySelectorAll(".chip:not(.hid)")];
    const ex=vis.filter(c=>c.dataset.k===v), pick=ex.length===1?ex[0]:(vis.length===1?vis[0]:null);
    if(pick){const f=pick.closest(".grp").dataset.f; toggle(f,pick.dataset.k); fl.value=""; filter(); $("#flt").focus()}
  } else if(e.key==="Escape"){fl.value="";filter()}
  else if(e.key==="ArrowLeft"&&!fl.value){e.preventDefault();back()}
  else if(e.altKey&&(e.key==="p"||e.key==="P")){e.preventDefault();same()}
  else if(e.altKey&&(e.key==="k"||e.key==="K")){e.preventDefault();star()}
}
function star(){cur.keeper=!cur.keeper;$("#star").classList.toggle("on",cur.keeper);$("#flt").focus()}
function same(){ if(!lastSaved)return; for(const f of ["medium","style","shape"])cur[f]=lastSaved[f].slice(); FAC.forEach(([f])=>drawChips(f)); $("#flt").focus() }
function store(skipped){
  const q=Q[i]; cur.skip=!!skipped; cur.secs=Math.round((Date.now()-t0)/100)/10;
  if(st.ans[q.id]&&st.ans[q.id].secs)cur.secs+=st.ans[q.id].secs;
  st.ans[q.id]=cur; if(!skipped&&(cur.medium.length||cur.style.length||cur.shape.length))lastSaved=cur; save();
}
function commit(){ if(i>=Q.length)return; cur.note=$("#note")?$("#note").value:cur.note; store(false); i++; render() }
function skip(){ if(i>=Q.length)return; store(true); i++; render() }
function back(){ if(i>0){i--;render()} }
function payload(){
  return JSON.stringify({board:B.id,exported:new Date().toISOString(),custom_labels:st.custom,
    answers:Q.filter(q=>q.id in st.ans).map(q=>{const a=st.ans[q.id];return {path:q.id,medium:a.medium,style:a.style,shape:a.shape,keeper:!!a.keeper,note:a.note||"",skipped:!!a.skip,prefilled:!!a.prefilled,secs:a.secs||0}})},null,1);
}
function download(){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([payload()],{type:"application/json"}));a.download=B.id+"_results.json";a.click()}
$("#exp").onclick=download;
function finish(){
  $("#count").textContent=done()+" of "+Q.length+" done";
  const cnt={medium:{},style:{},shape:{}}; let sk=0, kp=0, secs=0;
  Object.values(st.ans).forEach(a=>{if(a.skip)sk++; if(a.keeper)kp++; secs+=a.secs||0; if(!a.skip)for(const f in cnt)(a[f]||[]).forEach(l=>cnt[f][l]=(cnt[f][l]||0)+1)});
  const tb=f=>'<h3>'+f+'</h3><table>'+Object.entries(cnt[f]).sort((a,b)=>b[1]-a[1]).map(([l,n])=>'<tr><td>'+esc(l)+'</td><td>'+n+'</td></tr>').join("")+'</table>';
  main.innerHTML='<div class="done"><h2 style="margin-top:0">Done</h2><p>'+(done()-sk)+' labelled, '+sk+' skipped, '+kp+' keepers, about '+Math.round(secs/60)+' minutes.</p>'+tb("medium")+tb("style")+tb("shape")+
   '<div class="nav"><button class="primary" id="dl">Download results.json</button><button id="cp">Copy to clipboard</button><button id="rv">Review answers</button></div>'+
   '<p class="hint">Save the file into this _database folder (or tell Claude where it went).</p></div>';
  $("#dl").onclick=download;
  $("#cp").onclick=async()=>{try{await navigator.clipboard.writeText(payload());$("#cp").textContent="Copied"}catch(e){$("#cp").textContent="Copy failed - use Download"}};
  $("#rv").onclick=()=>{i=0;render()};
}
addEventListener("keydown",e=>{ // keys pressed while a button or the page had focus go back to the filter box
  const f=$("#flt"); if(!f||e.ctrlKey||e.metaKey||document.activeElement===f)return;
  const t=e.target&&e.target.tagName; if(t==="INPUT"||t==="TEXTAREA")return;
  if(e.key.length===1||e.key==="Enter"){f.focus()}
});
render();
</script></body></html>
"""


def src_of(rel):
    return "../" + quote(rel, safe="/")


def next_board_id(root):
    d = Path(root) / L.DB_DIR
    n = 1
    while (d / f"board_{n}.html").exists():
        n += 1
    return n


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Build a labelling board page.")
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=150, help="images in the board")
    ap.add_argument("--strategy", choices=["diverse", "uncertain", "mixed"], default="diverse")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--number", type=int, help="board number (default: next free)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing board page")
    a = ap.parse_args()

    root = Path(a.root)
    paths, emb = L.load_index(root)
    e = emb.astype(np.float32)
    n_id = a.number or next_board_id(root)
    bid = f"board_{n_id}"
    out = root / L.DB_DIR / f"{bid}.html"
    if out.exists() and not a.force:
        sys.exit(f"{out} already exists. Use --force, or leave --number out for the next free one.")
    seed = a.seed if a.seed is not None else 100 + n_id
    rng = np.random.default_rng(seed)
    used = used_paths(root, bid)
    pool = [i for i, p in enumerate(paths) if p not in used]
    if len(pool) < a.n:
        sys.exit(f"Only {len(pool)} unlabelled images left.")

    chosen = []
    if a.strategy in ("uncertain", "mixed"):
        m = margins(root, paths)
        k = a.n if a.strategy == "uncertain" else a.n // 2
        order = sorted(pool, key=lambda i: m[i])[: max(k * 4, 400)]
        chosen += pick_diverse(e, order, k, rng, seed)
    if len(chosen) < a.n:
        rest = [i for i in pool if i not in set(chosen)]
        chosen += pick_diverse(e, rest, a.n - len(chosen), rng, seed + 1)

    sel = [paths[i] for i in chosen]
    gs = guesses(root, sel)
    items = [{"id": p, "src": src_of(p), "folder": p.rsplit("/", 1)[0] if "/" in p else "(root)",
              "guess": gs.get(p, {})} for p in sel]
    board = {"id": bid, "title": f"Labelling board {n_id}", "tax": taxonomy(root), "items": items}
    html = (PAGE.replace("__TITLE__", board["title"])
            .replace("__BOARD__", json.dumps(board, ensure_ascii=False).replace("</", "<\\/")))
    out.write_text(html, encoding="utf-8")
    L.save_json(out.with_suffix(".key.json"), {"paths": sel, "strategy": a.strategy, "seed": seed})
    folders = {}
    for it in items:
        folders[it["folder"].split("/")[0]] = folders.get(it["folder"].split("/")[0], 0) + 1
    top = sorted(folders.items(), key=lambda kv: -kv[1])[:8]
    print(f"{len(items)} images ({a.strategy}) -> {out}")
    print("folders: " + ", ".join(f"{k} {v}" for k, v in top))


if __name__ == "__main__":
    main()

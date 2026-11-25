#!/usr/bin/env python3
"""train_probe.py - learn medium / style / shape tags from your labelling-board answers.

Reads every board_*_results.json in _database (plus the answers of hashtags quiz 4),
and for each facet (medium, style, shape) fits a small classifier on the CLIP embeddings.
The classifier starts from CLIP's own zero-shot text weights and is only allowed to move
away from them as far as the data justifies (a penalty on the change; the strength is
chosen by cross-validation), so it is never worse than the zero-shot tags by much and
improves as you label more. Labels you add yourself ("+ add") become new classes once
they have a few examples.

A facet is only applied to the wiki if cross-validation shows it beats the zero-shot
tags. Your own labels always win over any model, for the images you labelled.

Writes into _database\\clip_index:
  probe.json        {path: {facet: [[label, prob, "p"], ...]}}  learned tags, all images
  user_labels.json  {path: {medium, style, shape, keeper, note}}  your labels, all sources
  probe_report.json cross-validation numbers

  python train_probe.py "D:\\Dropbox\\! REF\\Design"
  python train_probe.py "D:\\Dropbox\\! REF\\Design" --rebuild     # then hashtags + wiki
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import local_index as L
import local_wiki as W

NONE_PROMPTS = {
    "style": ["a design with no particular style", "a plain generic image without a distinct visual style"],
    "shape": ["an image without any distinct repeated shape", "no clear geometric motif"],
}
FACET_DEFAULT = {"max": 2, "second_ratio": 0.15, "temp": 4.0, "debias": True}
LAMBDAS = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


# --------------------------------------------------------------------- labels

def load_labels(root):
    """{path: {facet: [labels]}} from board results and quiz 4 (boards win)."""
    root = Path(root)
    db = root / L.DB_DIR
    lab, extra = {}, {}
    # quiz 4: the choice letter maps to a label through the private key
    qf, kf = db / "hashtags_quiz_results.json", db / "hashtags_quiz.key.json"
    if qf.exists() and kf.exists():
        key = L.load_json(kf, {})
        for a in L.load_json(qf, {}).get("answers", []):
            k = key.get(a["path"])
            if not k or a.get("choice") not in ("A", "B", "C", "D"):
                continue
            facet = k["facet"]
            if facet not in ("medium", "style"):
                continue
            opt = next((o for o in k["options"] if o["k"] == a["choice"]), None)
            if opt is None:
                continue
            if opt["label"]:
                lab.setdefault(a["path"], {})[facet] = [opt["label"]]
            elif facet == "style":
                lab.setdefault(a["path"], {})[facet] = ["none"]
    n_board = 0
    for f in sorted(db.glob("board_*_results.json")):
        for a in L.load_json(f, {}).get("answers", []):
            if a.get("skipped"):
                continue
            d = lab.setdefault(a["path"], {})
            for facet in ("medium", "style", "shape"):
                if a.get(facet):
                    d[facet] = list(a[facet])
            ex = extra.setdefault(a["path"], {})
            ex["keeper"] = bool(a.get("keeper")) or ex.get("keeper", False)
            if a.get("note"):
                ex["note"] = a["note"]
            n_board += 1
    return lab, extra, n_board


def vocab(facet, root, lab, min_count):
    """(labels, prompts) for a facet: the prior vocabulary, the 'none' class, and custom labels with enough examples."""
    if facet == "shape":
        con = L.load_json(Path(__file__).with_name("design_concepts.json"), {})["groups"]["motif"]["labels"]
        prior = dict(con)
    else:
        prior = dict(L.load_json(W.HASHTAGS_FILE, {})["facets"][facet]["labels"])
    cnt = {}
    for d in lab.values():
        for lb in d.get(facet, []):
            cnt[lb] = cnt.get(lb, 0) + 1
    prompts = {k: (v if isinstance(v, list) else [v]) for k, v in prior.items()}
    if facet in NONE_PROMPTS:
        prompts["none"] = NONE_PROMPTS[facet]
    dropped = []
    for lb, n in sorted(cnt.items(), key=lambda kv: -kv[1]):
        if lb in prompts:
            continue
        if n >= min_count:
            nm = lb.replace("-", " ")
            prompts[lb] = [f"a design, {nm}", f"{nm}"]
        else:
            dropped.append((lb, n))
    return list(prompts), prompts, cnt, dropped


# ---------------------------------------------------------------------- model

def text_matrix(embedder, labels, prompts):
    T = []
    for lb in labels:
        v = embedder.texts(prompts[lb]).mean(axis=0)
        T.append(v / np.linalg.norm(v))
    return torch.tensor(np.stack(T), dtype=torch.float32)


def logits_of(X, W0, D, b0, b, s):
    return s * X @ (W0 + D).T + b0 + b


def fit(X, Y, W0, b0, s, lam, iters=60):
    c, d = W0.shape
    D = torch.zeros(c, d, requires_grad=True)
    b = torch.zeros(c, requires_grad=True)
    opt = torch.optim.LBFGS([D, b], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lp = torch.log_softmax(logits_of(X, W0, D, b0, b, s), dim=1)
        loss = -(Y * lp).sum() + lam * (D ** 2).sum() + 0.1 * (b ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return D.detach(), b.detach()


def score(P, Y):
    """Mean negative log mass on the true labels, top-1 and top-3 hit rates."""
    true = Y > 0
    mass = (P * true).sum(1).clamp_min(1e-9)
    top1 = true.gather(1, P.argmax(1, keepdim=True)).squeeze(1).float()
    t3 = P.topk(min(3, P.shape[1]), dim=1).indices
    top3 = true.gather(1, t3).any(1).float()
    return float(-mass.log().mean()), float(top1.mean()), float(top3.mean())


def cross_validate(X, Y, W0, b0, s, lams, folds=5, reps=2, seed=0):
    n = len(X)
    acc = {lam: [] for lam in [None] + lams}
    rng = np.random.default_rng(seed)
    zero = torch.zeros_like(W0), torch.zeros(W0.shape[0])
    for _ in range(reps):
        parts = np.array_split(rng.permutation(n), folds)
        for k in range(folds):
            te = torch.tensor(parts[k])
            tr = torch.tensor(np.concatenate([parts[j] for j in range(folds) if j != k]))
            P0 = torch.softmax(logits_of(X[te], W0, *zero[:1], b0, zero[1], s), dim=1)
            acc[None].append((*score(P0, Y[te]), len(te)))
            for lam in lams:
                D, b = fit(X[tr], Y[tr], W0, b0, s, lam)
                P = torch.softmax(logits_of(X[te], W0, D, b0, b, s), dim=1)
                acc[lam].append((*score(P, Y[te]), len(te)))
    out = {}
    for lam, rows in acc.items():
        w = np.array([r[3] for r in rows], float)
        out[lam] = [float((np.array([r[i] for r in rows]) * w).sum() / w.sum()) for i in range(3)]
    return out


# ------------------------------------------------------------------------ main

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Train tag classifiers from your labelling-board answers.")
    ap.add_argument("root")
    ap.add_argument("--min-images", type=int, default=40, help="labelled images a facet needs before it is trained")
    ap.add_argument("--min-count", type=int, default=3, help="examples a custom label needs to become a class")
    ap.add_argument("--margin", type=float, default=0.02, help="held-out log-loss gain needed over zero-shot to apply a facet")
    ap.add_argument("--rebuild", action="store_true", help="afterwards run local_wiki hashtags and build")
    a = ap.parse_args()

    root = Path(a.root)
    d = L.index_dir(root)
    paths, emb = L.load_index(root)
    idx = {p: i for i, p in enumerate(paths)}
    lab, extra, n_board = load_labels(root)
    lab = {p: v for p, v in lab.items() if p in idx}
    print(f"{len(lab)} labelled images ({n_board} from boards)")

    ul = {}
    for p in set(lab) | set(extra):
        if p in idx:
            ul[p] = {**lab.get(p, {}), **extra.get(p, {})}
    L.save_json(d / "user_labels.json", ul)

    cfg = L.load_json(W.HASHTAGS_FILE, {})["facets"]
    e32 = emb.astype(np.float32)
    embedder = L.Embedder(L.DEFAULT_MODEL, L.DEFAULT_PRETRAINED)
    Xall = torch.tensor(e32)
    probe, report = {p: {} for p in paths}, {}

    for facet in ("medium", "style", "shape"):
        g = {**FACET_DEFAULT, **cfg.get(facet, {})}
        if facet == "shape":
            g.update(second_ratio=0.3, debias=True)
        labels, prompts, cnt, dropped = vocab(facet, root, lab, a.min_count)
        ci = {lb: j for j, lb in enumerate(labels)}
        rows = [(p, [lb for lb in v[facet] if lb in ci]) for p, v in lab.items() if v.get(facet)]
        rows = [(p, ls) for p, ls in rows if ls]
        info = {"images": len(rows), "classes": len(labels), "dropped_labels": dropped}
        print(f"\n== {facet}: {len(rows)} labelled images, {len(labels)} classes"
              + (f", dropped rare custom labels: {dropped}" if dropped else ""))
        if len(rows) < a.min_images:
            print(f"   needs {a.min_images} labelled images; keeping the zero-shot tags")
            info["applied"] = False
            report[facet] = info
            continue
        W0 = text_matrix(embedder, labels, prompts)
        s = embedder.scale / g["temp"]
        b0 = torch.zeros(len(labels))
        if g["debias"]:
            b0 = -(s * Xall @ W0.T).mean(0)
        X = torch.stack([Xall[idx[p]] for p, _ in rows])
        Y = torch.zeros(len(rows), len(labels))
        for r, (_, ls) in enumerate(rows):
            for lb in ls:
                Y[r, ci[lb]] = 1.0 / len(ls)
        res = cross_validate(X, Y, W0, b0, s, LAMBDAS)
        print("   held-out        log-loss  top-1  top-3")
        print(f"   zero-shot        {res[None][0]:.3f}    {res[None][1]:.0%}   {res[None][2]:.0%}")
        for lam in LAMBDAS:
            print(f"   learned (pen {lam:>5g}) {res[lam][0]:.3f}    {res[lam][1]:.0%}   {res[lam][2]:.0%}")
        best = min(LAMBDAS, key=lambda l: res[l][0])
        gain = res[None][0] - res[best][0]
        # log-loss alone can improve just by softening over-confident probabilities, so the
        # learned model must also pick the right label at least as often as zero-shot does
        ok = gain >= a.margin and res[best][1] >= res[None][1]
        info.update(zero_shot=res[None], best_penalty=best, learned=res[best], applied=bool(ok))
        report[facet] = info
        print(f"   best penalty {best:g}: log-loss gain {gain:+.3f} -> " + ("APPLIED" if ok else "not applied (no clear gain yet)"))
        if not ok:
            continue
        D, b = fit(X, Y, W0, b0, s, best)
        with torch.no_grad():
            P = torch.softmax(logits_of(Xall, W0, D, b0, b, s), dim=1).numpy()
        mx, ratio = g["max"], g["second_ratio"]
        for i, p in enumerate(paths):
            order = np.argsort(-P[i])[:mx + 1]
            if labels[order[0]] == "none":
                probe[p][facet] = []
                continue
            keep = [j for j in order if labels[j] != "none"][:mx]
            keep = [keep[0]] + [j for j in keep[1:] if P[i, j] >= ratio * P[i, keep[0]]]
            probe[p][facet] = [[labels[j], round(float(P[i, j]), 3), "p"] for j in keep]

    L.save_json(d / "probe.json", probe)
    L.save_json(d / "probe_report.json", report)
    print(f"\nWrote probe.json (facets applied: {[f for f, r in report.items() if r.get('applied')] or 'none yet'}), user_labels.json")
    if a.rebuild:
        here = Path(__file__).with_name("local_wiki.py")
        for cmd in ("hashtags", "build"):
            subprocess.run([sys.executable, str(here), cmd, str(root)], check=True)


if __name__ == "__main__":
    main()

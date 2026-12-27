#!/usr/bin/env node
// Composes the public site from every branch: the default branch at the root,
// the others under /previews/<slug>/, plus an index at /previews/.
// Read-only for the repository. Local dry run:
//   git fetch origin && node scripts/build-preview-site.mjs _site
import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const SITE = "refsorter demo";
const outDir = resolve(process.argv[2] || "_site");
const git = (...a) => execFileSync("git", a, { encoding: "utf8" }).trim();
const slugify = b => b.replace(/\//g, "--").replace(/[^A-Za-z0-9._-]/g, "-");
const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

// Turns one branch's checkout into what visitors get.
// The demo draws its own sample images, so no library picture can reach the site.
function compose(src, dest) {
  const r = spawnSync(process.env.PYTHON || "python3", [join(src, "demo/build_demo.py"), dest], { cwd: src, encoding: "utf8" });
  if (r.status !== 0) throw Error((r.stderr || String(r.error)).trim());
}

function build(branch, dest) {
  const src = mkdtempSync(join(tmpdir(), "site-"));
  try {
    const tar = execFileSync("git", ["archive", branch.sha], { maxBuffer: 1 << 29 });
    const x = spawnSync("tar", ["-x", "-f", "-"], { cwd: src, input: tar, maxBuffer: 1 << 29 });
    if (x.status !== 0) throw Error("tar: " + x.stderr);
    mkdirSync(dest, { recursive: true });
    compose(src, dest);
  } finally { rmSync(src, { recursive: true, force: true }); }
}

const root = process.env.ROOT_BRANCH || "main";
const branches = git("for-each-ref", "refs/remotes/origin", "--sort=-committerdate",
  "--format=%(refname)%09%(objectname)%09%(committerdate:short)%09%(subject)")
  .split("\n").filter(Boolean).map(l => {
    const [ref, sha, date, ...s] = l.split("\t");
    return { name: ref.replace("refs/remotes/origin/", ""), sha, date, subject: s.join(" ") };
  }).filter(b => b.name !== "HEAD" && b.name !== "gh-pages");

rmSync(outDir, { recursive: true, force: true });
mkdirSync(join(outDir, "previews"), { recursive: true });
const trunk = branches.find(b => b.name === root);
if (!trunk) throw Error("Default branch not found: " + root);
build(trunk, outDir); // a broken default branch must fail the deploy
const rows = [["../", trunk]];
for (const b of branches) if (b !== trunk) {
  const dest = join(outDir, "previews", slugify(b.name));
  try { build(b, dest); rows.push(["./" + slugify(b.name) + "/", b]); }
  catch (e) { rmSync(dest, { recursive: true, force: true }); console.warn("Skipped " + b.name + ": " + e.message); }
}
writeFileSync(join(outDir, "previews", "index.html"), `<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="robots" content="noindex">
<title>${SITE} previews</title>
<style>body{font:16px/1.6 system-ui,sans-serif;max-width:44rem;margin:3rem auto;padding:0 1rem;background:#16171a;color:#e8e8ea}a{color:#d9e87c}li{margin:.8rem 0}small{color:#a0a3aa}</style>
<h1>${SITE} previews</h1><p>The first entry is the live site. Every other branch has its own copy.</p>
<ul>${rows.map(([h, b]) => `<li><a href="${esc(h)}">${esc(b.name)}</a><br><small>${b.date} · ${esc(b.subject)}</small></li>`).join("")}</ul></html>`);
writeFileSync(join(outDir, ".nojekyll"), "");
writeFileSync(join(outDir, "robots.txt"), "User-agent: *\nDisallow: /previews/\n");
console.log("Composed " + rows.length + " branch(es) into " + outDir);

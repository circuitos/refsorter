#!/usr/bin/env python3
"""Catalogue through a normal Claude/ChatGPT browser session, without API keys."""

import argparse
import base64
import json
import os
import sys
from pathlib import Path

from catalog_refs import (DEFAULT_ROOT, CATALOG_FILE, ask, discover_images, encode_image,
                          load_catalog, resolve_library, save_json, write_csvs)
from artists import (ARTIST_SYSTEM, ARTIST_TOOL, db_dir, ensure_artists, folder_hints)
from browser_session import BrowserSession, PROVIDERS, SessionStopped
from cleaning import clean_record
from record_schema import SYSTEM, RECORD_TOOL
from sorter import run_sort, undo_sort
from viewer import write_wiki


def session_rebuild(root, catalog):
    save_json(db_dir(root) / CATALOG_FILE, catalog)
    write_csvs(root, catalog)
    return write_wiki(root, catalog)


def session_lookup(session, names, hints):
    data = session.request(
        ARTIST_SYSTEM, {"names": names, "library_folders": hints},
        ARTIST_TOOL["input_schema"], job={"kind": "artists", "names": names, "hints": hints})
    entries = data["painters"]
    returned = [e["raw"] for e in entries]
    if len(returned) != len(set(returned)) or set(returned) != set(names):
        raise SessionStopped("Painter response does not match the requested names; nothing imported.")
    if any(not e["canonical"].strip() for e in entries):
        raise SessionStopped("Painter response contains an empty canonical name.")
    return entries


def session_artists(session, root, names):
    """Save one small index lookup at a time, through the same browser session."""
    hints = folder_hints(root)

    for i in range(0, len(names), 10):
        ensure_artists(root, names[i:i + 10], hints,
                       lookup_fn=lambda raws, supplied_hints: session_lookup(session, raws, supplied_hints))
        session.acknowledge()


def catalogue_sessions(root, images, catalog, session, limit=5):
    todo = [p for p in images if str(p.relative_to(root)) not in catalog]
    if limit:
        todo = todo[:limit]
    print("%d image(s) queued; saving after each response." % len(todo))
    for i, path in enumerate(todo, 1):
        rel = str(path.relative_to(root))
        encoded = encode_image(path)
        if encoded is None:
            print("Unreadable, skipped: " + rel)
            continue
        print("[%d/%d] %s" % (i, len(todo), rel), flush=True)
        data = session.request(SYSTEM, {"path": rel}, RECORD_TOOL["input_schema"],
                               image_bytes=base64.b64decode(encoded),
                               job={"kind": "image", "path": rel})
        # Only the application supplies paths/provenance, never the model.
        record = {key: data[key] for key in RECORD_TOOL["input_schema"]["properties"]}
        record["path"] = rel
        record["catalogued_by"] = session.provider + " web session (model selected in browser)"
        catalog[rel] = clean_record(record)
        save_json(db_dir(root) / CATALOG_FILE, catalog)
        session.acknowledge()


def recover_pending(session, root, catalog):
    """Finish the saved job before starting a different scope or menu action."""
    pending = session.pending
    if not pending:
        return
    job = pending.get("job") or {}
    kind = job.get("kind")
    if kind == "image":
        rel = job["path"]
        # Crash after saving the catalogue but before acknowledging: already committed.
        if rel in catalog:
            session.acknowledge()
            return
        path = (root / rel).resolve()
        try:
            path.relative_to(root.resolve())
        except ValueError:
            raise SessionStopped("Pending image is outside this library.")
        catalogue_sessions(root, [path], catalog, session, limit=1)
    elif kind == "artists":
        # Use the original hints and names so recovery keeps the same signature.
        names, hints = job["names"], job["hints"]

        def lookup(raws, unused_hints):
            return session_lookup(session, names, hints)

        ensure_artists(root, names, hints, lookup_fn=lookup)
        session.acknowledge()
    else:
        raise SessionStopped("Unrecognized pending job; inspect the saved state before discarding it.")


def session_parser():
    parser = argparse.ArgumentParser(description="Catalogue using normal Claude/ChatGPT browser sessions; no model APIs.")
    parser.add_argument("folder", nargs="?", help="Image folder (prompts if omitted)")
    parser.add_argument("--provider", choices=sorted(PROVIDERS))
    parser.add_argument("--browser", choices=["chrome", "msedge", "chromium"], default="chrome")
    parser.add_argument("--profile-dir", type=Path, help="Dedicated browser profile; never use your daily profile")
    parser.add_argument("--selectors", type=Path, help="JSON selector overrides, keyed by provider")
    parser.add_argument("--timeout", type=int, default=300, help="Maximum seconds per reply (default 300)")
    parser.add_argument("--limit", type=int, default=5, help="Images per run (default 5; 0 means all pending)")
    parser.add_argument("--discard-pending", action="store_true", help="Explicitly discard a pending request after review")
    return parser


def main():
    args = session_parser().parse_args()
    if args.limit < 0 or args.timeout < 10:
        raise SystemExit("--limit must be nonnegative and --timeout at least 10 seconds.")
    print("\nReference library - browser sessions (experimental, no model APIs)")
    scan = args.folder or ask("Folder to catalogue [%s]: " % DEFAULT_ROOT).strip().strip('"') or DEFAULT_ROOT
    scan_root = Path(scan).expanduser().resolve()
    if not scan_root.is_dir():
        raise SystemExit("Folder not found: " + str(scan_root))
    root, catalog, finished = resolve_library(scan_root)
    if finished:
        return
    try:
        scan_root.relative_to(root)
    except ValueError:
        raise SystemExit("The library must be the scanned folder or one of its parents.")
    recurse = not ask("Include subfolders? [Y/n]: ").strip().lower().startswith("n")
    images = discover_images(scan_root, recurse)
    print("%d images found; %d already catalogued in this library." % (len(images), len(catalog)))
    print("1) Show pending image count (local, no browser)")
    print("2) Catalogue pending images through Claude / ChatGPT")
    print("3) Complete painter names, dates and biographies through the chat")
    print("4) Rebuild the offline viewer and CSVs")
    print("5) Sort into painter folders (preview and confirmation first)")
    print("6) Undo the last sort")
    choice = ask("> ").strip()
    rebuild = lambda cat: session_rebuild(root, cat)
    if choice == "1":
        print("%d pending image(s)." % sum(str(p.relative_to(root)) not in catalog for p in images))
        return
    if choice == "4":
        print("Built " + str(rebuild(catalog)))
        return
    if choice == "6":
        undo_sort(root, catalog, rebuild)
        return
    if choice not in ("2", "3", "5"):
        print("No action selected.")
        return
    if choice in ("3", "5") and not catalog:
        print("Catalogue images first (option 2).")
        return
    provider = args.provider or ask("Provider [chatgpt/claude]: ").strip().lower()
    if provider not in PROVIDERS:
        raise SystemExit("Choose chatgpt or claude.")
    profile = args.profile_dir or (Path(os.environ.get("LOCALAPPDATA", Path.home()))
                                   / "refsorter" / "browser-profiles" / provider)
    state_path = db_dir(root) / (".session_" + provider + ".json")
    if args.discard_pending and state_path.exists():
        if ask("The chat may already contain a reply. Discard its pending job? [y/N]: ").lower() == "y":
            save_json(state_path, None)
        else:
            return
    selectors = json.loads(args.selectors.read_text(encoding="utf-8")) if args.selectors else {}
    # Register this library before any upload, including a failed first request,
    # so scans of a subfolder can find and resume its saved state.
    save_json(db_dir(root) / CATALOG_FILE, catalog)
    try:
        with BrowserSession(provider, state_path, profile, channel=args.browser,
                            timeout=args.timeout, selectors=selectors.get(provider), ask=ask) as session:
            recover_pending(session, root, catalog)
            if choice == "2":
                catalogue_sessions(root, images, catalog, session, limit=args.limit)
            elif choice == "3":
                names = sorted({r["artist"] for r in catalog.values() if r.get("artist")
                                and r.get("artist_confidence") in ("given", "high")})
                session_artists(session, root, names)
            else:
                # Artist resolution is supplied explicitly: this route cannot fall
                # back to the Anthropic API even if an API key exists in the environment.
                def lookup(names, hints):
                    return session_lookup(session, names, hints)
                run_sort(root, scan_root, catalog, recurse, rebuild, lookup_fn=lookup)
                session.acknowledge()
    except KeyboardInterrupt:
        print("\nStopped. Saved results are kept; the next run recovers the pending chat.")
    except Exception as exc:
        print("\nStopped: %s\nSaved results are kept. Check the browser/session setup before resuming." % exc)
    finally:
        print("Viewer: " + str(rebuild(catalog)))


if __name__ == "__main__":
    main()

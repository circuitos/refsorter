#!/usr/bin/env python3
"""Build the single-file version of catalog_refs.py.

Reads the repo modules plus templates/wiki.html and writes dist/catalog_refs.py,
one self-contained script with no local imports. That file is the one to copy
to the Desktop and run directly:

    python make_standalone.py
    (then copy dist/catalog_refs.py wherever you like)
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "dist" / "catalog_refs.py"

TEMPLATE_SENTINEL = "WIKI_TEMPLATE = None  # the standalone build inlines templates/wiki.html here"
SPLICE_COMMENT = (
    "# Imported below the settings on purpose: make_standalone.py splices each\n"
    "# module's source in at its import line, keeping the config at the top.\n"
)
_LOCAL_IMPORT = re.compile(r"^from (record_schema|cleaning|artists|viewer|sorter|catalog_refs|browser_session) import (?:\([^)]*\)|[^\n]*)\n", re.M)
_DOCSTRING = re.compile(r'\A("""|\'\'\')(?s:.*?)\1\n+')


def module_body(name):
    """A module's source with its docstring and local imports removed."""
    src = (HERE / (name + ".py")).read_text(encoding="utf-8")
    src = _DOCSTRING.sub("", src)
    src = _LOCAL_IMPORT.sub("", src)
    return src.strip("\n")


def banner(label):
    return "# " + "-" * 75 + " " + label + "\n\n"


def main():
    sessions = "--sessions" in sys.argv[1:]
    output = OUT.with_name("catalog_sessions.py") if sessions else OUT
    template = (HERE / "templates" / "wiki.html").read_text(encoding="utf-8")
    if '"""' in template or template.endswith("\\"):
        raise SystemExit("templates/wiki.html cannot be inlined as a raw triple-quoted string.")

    viewer_src = module_body("viewer")
    if TEMPLATE_SENTINEL not in viewer_src:
        raise SystemExit("viewer.py is missing the WIKI_TEMPLATE sentinel line.")
    viewer_src = viewer_src.replace(TEMPLATE_SENTINEL, 'WIKI_TEMPLATE = r"""' + template + '"""')

    out = (HERE / "catalog_refs.py").read_text(encoding="utf-8")
    out = out.replace(SPLICE_COMMENT, "")
    for line, body in [
        ("from record_schema import SYSTEM, RECORD_TOOL\n", banner("record schema") + module_body("record_schema")),
        ("from cleaning import clean_record\n", banner("record cleaning") + module_body("cleaning")),
        ("from artists import ARTISTS_FILE, DB_DIR, db_dir, ensure_artists, folder_hints\n", banner("artist database") + module_body("artists")),
        ("from viewer import write_wiki\n", banner("wiki viewer") + viewer_src),
        ("from sorter import run_sort, undo_sort, PLAN_FILE, UNDO_FILE\n", banner("painter-folder sorter") + module_body("sorter")),
    ]:
        if out.count(line) != 1:
            raise SystemExit("expected exactly one line %r in catalog_refs.py" % line)
        out = out.replace(line, body + "\n\n")

    if sessions:
        out = out.rsplit('if __name__ == "__main__":', 1)[0]
        out += banner("browser session transport") + module_body("browser_session") + "\n\n"
        out += banner("browser session menu") + module_body("catalog_sessions") + "\n"

    output.parent.mkdir(exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    print("wrote %s (%d lines)" % (output.relative_to(HERE), out.count("\n")))


if __name__ == "__main__":
    main()

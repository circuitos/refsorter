# refsorter

## Nueva variante: sesiones de Claude y ChatGPT, sin API

La rama `codex/chat-sessions` incorpora **`catalog_sessions.py`**, una entrada
independiente que utiliza el chat del navegador para catalogar imágenes y
completar el índice de pintores. No necesita claves API ni el paquete Anthropic.
El programa original `catalog_refs.py` mantiene su funcionamiento por API.

**Estado: experimental.** La automatización depende de la interfaz de cada web;
sus selectores iniciales no están verificados contra una cuenta real. Las pruebas
de navegador usan páginas simuladas locales. Las condiciones de
[Anthropic](https://www.anthropic.com/legal/consumer-terms) restringen el acceso
automatizado salvo autorización expresa, y las de
[OpenAI](https://openai.com/policies/row-terms-of-use/) restringen la extracción
automática de respuestas. Esta variante no es una integración oficial ni una
garantía de que ambos servicios permitan ejecutarla con tu cuenta. Usa las
condiciones aplicables a tu cuenta como referencia antes de ejecutarla.

### Instalación y uso en Windows

Necesitas **Python 3.10 o posterior** y Chrome o Edge. Desde esta carpeta:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-sessions.txt
.\.venv\Scripts\python.exe catalog_sessions.py --provider chatgpt
# Para Claude:
.\.venv\Scripts\python.exe catalog_sessions.py --provider claude
# Para Edge, una carpeta concreta y diez imágenes como máximo:
.\.venv\Scripts\python.exe catalog_sessions.py "F:\Mis referencias" --provider claude --browser msedge --limit 10
```

1. Selecciona la biblioteca y la opción del menú.
2. Se abre un navegador con un **perfil dedicado**. Inicia sesión normalmente
   la primera vez; después se conserva. Selecciona el modelo en la web y vuelve
   a la consola para continuar. No copia la sesión de tu Chrome habitual.
3. El programa abre un chat nuevo por imagen, adjunta una copia JPEG reducida,
   envía las instrucciones y valida la respuesta JSON. Guarda cada resultado.
4. Ejecuta la opción 3 para completar el índice de pintores. La opción 5 también
   consulta el chat si faltan pintores antes de mostrar el plan de organización.

El menú permite catalogar, completar pintores, regenerar el visor, organizar
carpetas y deshacer la última organización. Visor, CSV y organización conservan
el formato de las bibliotecas existentes. Los originales no se modifican al
catalogar. La organización muestra un plan y pide confirmación antes de mover.

Por defecto procesa **5 imágenes** por ejecución; `--limit 0` procesa todas las
pendientes. No cambia el modelo automáticamente: usa la selección que conserve
la web al abrir chats nuevos. La procedencia registra el proveedor y la sesión
web, sin inventar un identificador de modelo. Consume los límites normales de
tu cuenta; no proporciona uso ilimitado ni el precio/descuento de la API Batch.

### Interrupciones y cambios en la web

Los resultados confirmados están en `_database/catalog.json`; el trabajo en
curso queda en `_database/.session_chatgpt.json` o `.session_claude.json`.
Al volver a ejecutar con el mismo proveedor, se recupera primero ese trabajo.
Si se interrumpió antes de guardar la URL del chat, pide que la pegues desde el
historial. **No reenvía automáticamente una solicitud de estado incierto.**
Si el archivo original cambió o se movió mientras estaba pendiente, detente y
revisa el chat antes de descartar el trabajo.

Ante una sesión caducada, límite de uso, respuesta incompleta o cambio de
interfaz, se detiene como máximo al vencer `--timeout` (300 segundos por defecto).
Corrige la situación en la web y vuelve a ejecutar. No incorpora resolución de
CAPTCHA, evasión de límites, extracción de cookies ni endpoints privados.
`Ctrl+C` conserva los resultados. El cierre también regenera el visor con lo
que se haya guardado. No ejecutes dos procesos sobre la misma biblioteca a la vez.

Para abandonar expresamente una solicitud pendiente, revisa antes su chat y
ejecuta con `--discard-pending`; pide confirmación y el siguiente intento puede
generar una segunda respuesta en otro chat.

Los selectores se pueden adaptar sin tocar el código con `--selectors archivo.json`:

```json
{
  "claude": {
    "editor": "div.ProseMirror[contenteditable='true']",
    "send": "button[aria-label='Send message']",
    "response": ".font-claude-response"
  }
}
```

Las claves admitidas son `editor`, `upload`, `attachment`, `upload_busy`, `send`,
`response` y `stop`. Usa los selectores de la interfaz que ves en tu navegador;
no elimines la comprobación de adjuntos para forzar el envío de imágenes.

En Windows, el perfil se guarda fuera del repositorio en
`%LOCALAPPDATA%\refsorter\browser-profiles\<proveedor>`. Contiene tu sesión:
no lo compartas ni lo añadas a Git. `--profile-dir` permite elegir otro directorio
**dedicado y vacío al primer uso**. Cierra la otra instancia si indica que está
ocupado. Para Chromium: `python -m playwright install chromium` y
`--browser chromium`; Chrome/Edge instalados no necesitan esa descarga.

### Versión de un solo archivo y pruebas

```powershell
.\.venv\Scripts\python.exe make_standalone.py --sessions
.\.venv\Scripts\python.exe dist\catalog_sessions.py --help
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tests\browser_smoke.py
```

`dist/catalog_sessions.py` se puede copiar a otra carpeta; sigue necesitando
las dependencias de `requirements-sessions.txt` y el navegador instalado.
Las pruebas cubren guardado parcial, recuperación sin reenvío, respuestas
inválidas, conservación de originales e índice de pintores sin llamadas API.
La prueba de navegador usa Chrome sin sesión y sustituye las dos webs por
páginas de prueba locales: no sube imágenes ni contacta con Claude/ChatGPT.

---

## Versión original por API

Contextualises a folder of painter reference images. Point it at your library
and it identifies each work with Claude's vision (via the Message Batches API,
which costs half the normal rate), then builds a searchable offline wiki of
the whole collection. Cataloguing never moves, renames, or writes over an
image: your files are read, never touched. The one thing that ever moves a
file is the sorter (menu option 5), which only acts on a plan it has shown
you first, and every sort can be undone in one step.

## Local visual index (no API, no tokens)

`local_index.py` embeds every image with a CLIP model on your own GPU and lets
you search the folder by concept ("spiral"), by example, or by keyword tag.
Nothing leaves your machine and originals are never touched. It is meant for
libraries that are not paintings (design, signage, posters ...), where the
painter-centred catalogue does not fit.

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe local_index.py index  "D:\Dropbox\! REF\Design"
.\.venv\Scripts\python.exe local_index.py search "D:\Dropbox\! REF\Design" spiral -n 80 --open
.\.venv\Scripts\python.exe local_index.py tag    "D:\Dropbox\! REF\Design"
```

`index` saves a shard every 256 images, so you can stop it and re-run to resume
(`--no-recurse` limits it to the files directly in the folder). `search` writes
a thumbnail page to `_database\search_<query>.html`; combine `--avoid`, `--like`,
`--folder` and `--tag`. `tag` assigns keywords from `design_vocab.json` (edit it
freely) and writes `_database\clip_index\tags.csv`.

### Design wiki (browse and search the folder)

`local_wiki.py` turns that index into a browsable page, `design_wiki.html`, next
to the images: thumbnail grid, folder list, concept chips (format, look, shapes,
subject, layout, mood from `design_concepts.json`), real pixel colours, "more like
this", a Saved list you can export, and Surprise me. Run `serve` and the search box
also understands free text through CLIP ("green sci-fi interface with dials").

```powershell
.\.venv\Scripts\python.exe local_wiki.py prepare  "D:\Dropbox\! REF\Design"   # thumbnails + colours, resumable
.\.venv\Scripts\python.exe local_wiki.py concepts "D:\Dropbox\! REF\Design"
.\.venv\Scripts\python.exe local_wiki.py build    "D:\Dropbox\! REF\Design"
.\.venv\Scripts\python.exe local_wiki.py serve    "D:\Dropbox\! REF\Design" --open
```

Opened by double-click the page still works (word search over tags, folders and any
`local_describe.py` descriptions); smart search needs `serve`. Thumbnails go to
`_database\thumbs`.

#### Teaching it your taste (labelling board)

Zero-shot CLIP gets medium and style right about 40-50% of the time. To do better,
label a few hundred images yourself and let a classifier learn from them:

```powershell
.\.venv\Scripts\python.exe make_board.py "D:\Dropbox\! REF\Design"            # board_1.html, 150 images (~10-15 min)
# open _databaseoard_1.html, tick labels, "Export results", save into _database
.\.venv\Scripts\python.exe train_probe.py "D:\Dropbox\! REF\Design" --rebuild # learn, then hashtags + wiki
.\.venv\Scripts\python.exe make_board.py "D:\Dropbox\! REF\Design" --strategy uncertain   # next board
```

The board is keyboard-driven (type part of a label, Enter ticks it; Enter on an empty
box saves and moves on; Shift+Enter skips; Alt+P repeats the last answer; Alt+K stars a
keeper) and lets you add your own labels. `train_probe.py` starts from CLIP's text weights,
moves away from them only as far as cross-validation justifies, and applies a facet only
if it beats zero-shot on held-out images. Your own labels always override the model.
In the wiki, tags show their source on hover: folder name, labelled by you, learned, or CLIP guess.

## What it produces

Only `wiki.html` sits at the library root, next to your images — it has to,
because it references them by relative path. Every other working file lives
in a `_database` folder at the root, keeping the library itself tidy.
Libraries created before this layout are tidied automatically on the next
run.

| File | Where | What it is |
| --- | --- | --- |
| `wiki.html` | library root | A self-contained viewer. Double-click it, no internet needed. |
| `catalog.json` | `_database` | The master file. Everything else is generated from it. |
| `catalog.csv` | `_database` | The same data as a spreadsheet, for Excel or Sheets. |
| `review_queue.csv` | `_database` | Only the items where the artist attribution is an uncertain guess. |
| `artists.json` | `_database` | The artist index: one entry per painter. Hand-editable. |

`catalog.json` is the single source of truth. The CSVs and `wiki.html` are
derived from it and can be rebuilt at any time for free (menu option 4).

Each record holds: artist, confidence, title, date, movement, medium, subject,
palette, composition notes, work-specific context, and search tags — plus
provenance: `catalogued_by` names the model whose eyes made the record, and
`reviewed_by` is set once a stronger model has re-checked it. Both show on
the card in the wiki and are searchable (type "haiku" or "fable"). Facts
about the *painter* (years, nationality, school, one bio) live once per
artist in `artists.json`, not repeated per image — see "The artist index". Artist
names found in your folder and file names are taken as ground truth; the model
only guesses when the path tells it nothing, and it reports honest confidence
when it does. Uncertain guesses are flagged for review.

## Setup

You need Python 3 with two packages, and an Anthropic API key
(from https://console.anthropic.com/).

```
pip install -r requirements.txt
```

Set the key in PowerShell (once, then restart the terminal):

```powershell
setx ANTHROPIC_API_KEY "sk-ant-..."
```

## Running it

```
python catalog_refs.py
```

It asks for the folder to catalogue, whether to include subfolders, and what to
do. One catalogue can span a whole library: if the folder you point at sits
inside a folder that already has a catalogue, the tool grows that existing
library instead of starting a separate one, so you can catalogue a subfolder at
a time and everything lands in one master viewer at the root. You can also move
an existing library to another folder (image links are fixed automatically) or
start a fresh one. The menu options:

1. **Estimate the cost.** Free, no API key used, nothing sent anywhere.
2. **Test run on 25 images.** A small charge, to check the quality first.
3. **Full run.** The real thing. Before it starts you choose the order —
   library order, or highest-resolution images first — and can give it a
   spend cap in dollars: it measures every image locally (free), sends only
   as much as the cap covers, and leaves the rest for a later run. Progress
   is saved batch by batch; if the run is interrupted — or your API credit
   runs out mid-way — run it again whenever, even next month, and it
   continues exactly where it stopped. Anything that failed is simply
   retried on the next run.
4. **Rebuild the viewer** from existing results. Free.
5. **Sort catalogued images into painter folders.** Shows its full plan
   first; nothing moves until you say so. See below.
6. **Undo the last sort.** Replays the journal in reverse.

The sensible order is 1, then 2, then 3.

Expect roughly $0.006 per image on Sonnet batch pricing, so a 5,000 image
library is in the $15 to $30 range. Option 1 gives you the real number for
your folder before you spend anything. Model IDs and prices drift; both live
at the top of `catalog_refs.py` as plain editable settings, with a note of
when they were last checked.

## The artist index

`_database/artists.json` holds one entry per painter: canonical
name, birth/death years, nationality, primary school, a single 60-word bio,
and a Wikipedia title, plus an alias map that folds spelling variants
("Theodoros Ralli" / "Theodoros Rallis") onto one painter. It exists so
artist-level facts are generated **once**, not re-told slightly differently
on every card by that painter.

- It fills itself in automatically after each catalogue run: any painters new
  to the catalogue get looked up in one small text-only API call (no images,
  well under a cent for a whole library).
- The wiki shows the entry as an "About the painter" panel on every work by
  that painter, and search reaches it too — searching "Swedish" finds all
  works by Swedish painters even when no record mentions it.
- It is plain JSON and hand-editable. Your edits win: lookups only fill
  fields that are still empty, never overwrite a value.
- To backfill bios for works catalogued before the index existed, run
  option 3 on an already-done folder: nothing is re-sent, but the index is
  topped up and the wiki rebuilt.

Because the biography lives here, the per-image `context` field is
work-specific by instruction — which also trims the output tokens each
image pays for.

## Sorting into painter folders

Cataloguing does the expensive looking; sorting is a cheap, deterministic file
operation on top of it. Point the tool at a messy folder, catalogue it (option
2 or 3), then choose option 5. It works in three stages:

1. **Artist index.** Painter identities come from the index above; any
   names it does not know yet are looked up first. If a year is wrong, edit
   `artists.json` and it stays fixed.
2. **Plan.** Every proposed move is written to `_database/sort_plan.csv` and summarised.
   Nothing has moved yet. Open the CSV and delete any rows you disagree with,
   then re-run option 5 and choose `a` to apply the edited plan.
3. **Apply.** Files move, every operation is journaled to `_database/sort_undo.json`,
   the catalogue's paths are rewritten, and the CSVs and wiki are rebuilt so
   no links break. Option 6 replays the journal in reverse.

The rules it sorts by:

- Folders are named in the library's existing convention:
  `John Singer Sargent 1856-1925`, or `Dean Mitchell 1957-present` for living
  painters, or the bare name when the years are not securely known.
- When you sort a subfolder, it asks where the images should end up. The
  default keeps painter folders **inside the folder each image already lives
  in** (its top-level subfolder of the scanned root), so grouping folders
  like `! RUSSIANS` keep their meaning. The alternative (`r`) empties a
  staging folder **outward**: everything sortable joins the painter folders
  at the library root — the right choice for an "unsorted" dump folder.
- Only records whose attribution is secure (`given` or `high` confidence)
  move. Everything uncertain stays exactly where it is — those are the
  `review_queue.csv` items.
- A file already sitting in its painter's folder is left alone; a file
  sitting in a *different* painter's folder is pulled out to the scanned
  root's folder for its real painter.
- Optionally, existing painter folders that lack years get them added
  (`Anders Zorn` → `Anders Zorn 1860-1920`); folders whose years disagree
  with the artist index are only flagged, never auto-renamed. Folder renames are
  journaled and undoable like everything else.
- If two files would land in the folder with the same name, the newcomer gets
  a ` (2)` suffix rather than overwriting. Emptied folders are left in place.

## Single-file version

The repo is split into modules for development, but the Desktop workflow is
one file you can copy anywhere:

```
python make_standalone.py
```

This writes `dist/catalog_refs.py`, a self-contained script that behaves
identically to running from the repo.

## Layout

| File | Contents |
| --- | --- |
| `catalog_refs.py` | Entry point: settings, interactive menu, batch logic. |
| `record_schema.py` | The system prompt, the tool schema, and the movement canon. |
| `cleaning.py` | The repair pipeline every record passes through. |
| `artists.py` | The artist index: canonical names, years, bios, aliases. |
| `sorter.py` | The painter-folder sorter: plan, apply, undo. |
| `viewer.py` + `templates/wiki.html` | The offline wiki builder and its page template. |
| `make_standalone.py` | Inlines everything into `dist/catalog_refs.py`. |

## Rules the code lives by

These are deliberate. Changes should not break them.

- Cataloguing never moves, renames, or overwrites an image. All working
  files go into `_database` at the library root; `wiki.html` alone sits at
  the root itself, because its image links are relative and break anywhere
  else. Legacy root-level layouts are migrated automatically
  (`migrate_layout`). The sorter (`sorter.py`) is the single, explicit
  exception: it moves files only from a plan the user has seen, journals
  every operation to `sort_undo.json`, keeps the catalogue's paths in sync,
  and can undo the whole sort in one step. Nothing else may move a file.
- Image paths are stored relative to the library root, and a run on a subfolder
  grows the nearest existing library at or above it (`find_library_root`), so
  the whole tree shares one master catalogue and one viewer. Moving a library
  (`reposition_library`) rewrites those relative paths so links keep resolving.
- `wiki.html` stays one self-contained file that works over `file://` with
  zero network dependencies. It references images by relative path, which is
  why it must live in the library root.
- Every record passes through the cleaning pipeline, both fresh from the API
  and when an existing catalogue is loaded. This auto-repairs old data. The
  order is fixed: strip leaked tool syntax, coerce tags to a list, normalise
  the movement onto the canonical list, recompute the review flag.
- `needs_review` flags artist uncertainty only. A securely named artist with
  an unknown title or date is not review-worthy.
- Artist-level facts live once in `artists.json`, keyed by canonical name
  with an alias map for variants. Lookups only fill empty fields — a value
  the user edited by hand is never overwritten. Per-image `context` stays
  about the work, never the painter's biography.
- `MOVEMENT_CANON` and `MOVEMENT_INFO` stay in sync: every canon value has an
  info entry with years, blurb, and wiki slug ("Other" has null years/wiki).
- Batches are chunked at 1,000 requests / 200 MB, the in-flight batch id is
  persisted to `_database/.catalog_state.json` for resume, and failed items are
  simply absent from the catalogue so a re-run retries them.
- `max_tokens: 700` and the 60-word caps in the prompt are cost controls.
- Paths with `! `, spaces, and backslashes are normal here. Test with them.
- User data (catalogues, state, images) is never committed to this repo.

## Online demo

Every push rebuilds <https://circuitos.github.io/refsorter/>, with one copy per
branch under `/previews/`. `demo/build_demo.py` draws 60 abstract images and runs
the real `prepare` and `build` steps on them, so changes to the wiki can be seen
without an image library. Tags and matches are set by the script because the
CLIP model does not run there. Never add real reference images to the demo: the
page is public. Local check: `python demo/build_demo.py _site` (needs numpy and
Pillow).

## Recovery

If the original computer is lost, [RECOVERY.md](RECOVERY.md) lists what is not in Git and how to get it back.

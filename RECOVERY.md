# Recovery: what is not in this repository

The code is complete. The image library and everything learned about it are never committed, because the images belong to other people. Last checked: 2026-12-25. Update this file when something new is kept out of Git.

| Missing | Where it lives | How to get it back |
| --- | --- | --- |
| The images | The library folder | Only from that folder's own backup |
| `_database/*_results.json`, and exported board labels | Inside the library | **Cannot be rebuilt.** These are answers given by hand, and the learned tags depend on them |
| `_database/clip_index/`, `_database/thumbs/` | Inside the library | `local_index.py index`, then `local_wiki.py prepare` |
| `design_wiki.html`, hashtags and concepts | Inside the library | `local_wiki.py concepts`, `hashtags` and `build` |
| Painter catalogue (`catalog.json`, `wiki.html`) | Inside the library | Run the cataloguer again. It uses the paid API |
| `ANTHROPIC_API_KEY` | The computer's environment | Create a new key |
| `.browser-profiles/` | This folder | Sign in again. It holds login sessions, so never copy or commit it |
| `.venv/`, `dist/` | This folder | Install the requirements files; run `make_standalone.py` |

The library sits in a synced folder, so its `_database` folder is backed up along with the images.

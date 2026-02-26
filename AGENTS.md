# AGENTS.md

## Cursor Cloud specific instructions

### Overview

Horse Pen Optimizer — a static browser-based web app (no backend, no database, no build step). Users upload a game screenshot; the app auto-detects a tile grid, classifies tiles, and solves a MILP to find optimal wall placements. All computation runs client-side via WASM GLPK in a Web Worker.

### Running the app

Serve static files over HTTP (required for ES module Workers + WASM):

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/index.html`. See `README.md` for usage details.

### Tests

- **JS tests:** `npm run test:js` — parsing robustness tests using `pngjs` (Node.js)
- **JS portal tests:** `node tests/js/test_js_portals.js` — portal detection tests
- **Python tests:** `python3 tests/python/verify_parsing_robustness.py` — parsing robustness via Python
- **Python MILP:** `python3 milp_solver.py <image> --walls <k>` — ground-truth solver verification

Python test dependencies: `pulp`, `numpy`, `pillow` (install with pip).

### Notes

- No bundler, no build step — all JS is loaded via `<script>` tags.
- No linter is configured in the project.
- Test fixtures live in `tests/fixtures/` and are committed for regression testing.
- The `vendor/glpk/` directory contains a vendored WASM build of GLPK — do not modify.

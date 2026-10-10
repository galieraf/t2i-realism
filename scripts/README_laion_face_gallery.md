# LAION-Face review gallery

A local browser interface for manually reviewing the downloaded LAION-Face
collection. It reads `data/laion_face/metadata.csv` (or `metadata.jsonl`) and
works when that dataset directory is a symlink to cluster storage.
The current collection contains 5,000 downloaded photos. The 50,000-entry
candidate pool also contains undownloaded URLs; those are not reviewable photos.

## Start on the cluster

From the repository root:

```bash
.venv/bin/python scripts/review_laion_face.py
```

The server prints `http://127.0.0.1:8765`. It needs no GPU or additional web
framework. Python's standard library handles the server and SQLite; the existing
Pillow installation produces small, cached previews. Without Pillow, the gallery
uses original images for previews. Thumbnails never alter the source photos.

To open a server running on the cluster in your computer's browser, keep the
server terminal open and run this **on your computer**, in another terminal:

```bash
ssh -N -L 8765:127.0.0.1:8765 galieraf@login3.rci.cvut.cz
```

Then open **http://127.0.0.1:8765** on your computer. Use the actual SSH hostname
you normally connect to if it differs; the tunnel must reach the node running
the server. VS Code Remote SSH users can instead forward port **8765** from the
Ports panel. If local port 8765 is occupied, forward `8766:127.0.0.1:8765` and
open `http://127.0.0.1:8766`. The default server listens only on loopback.

Ctrl+C stops the server. Start it again with the same command to resume.

## Review

- Select **English / Русский** in the gallery header, or **EN / RU** in the
  photo viewer. The interface updates immediately and remembers the language
  in this browser. Captions, notes, saved tags and exported data stay unchanged.
  Quick-tag labels use the selected language; adding one creates a tag in that
  language, and its equivalent in either language is recognized when toggling.
- Click any photo for a large view, the original LAION caption, detected face
  boxes and detector confidence. Source URL, license/NSFW fields, hashes and the
  full metadata are available under “Источник и все метаданные”.
- **A** = keep, **R** = exclude, **L** = later, **U** = clear the decision.
  Physical letter keys also work with a Russian keyboard layout.
- **Left/Right** = previous/next, **B** = face boxes, **Z** = original pixel size,
  **Ctrl/Cmd+Z** = undo the last change in this browser session, **Esc** = close.
  Letter shortcuts are inactive while typing notes or tags.
- Automatic advance happens after a decision is successfully saved. Turn it off
  in the viewer header to stay on a photo. A photo cannot be accepted until its
  image has loaded.
- Notes and comma-separated tags save automatically after a short pause, and
  before navigating away or closing the viewer. Failed saves keep the current
  photo open. “Сохранить заметку” also saves explicitly.
- Use the sidebar to inspect kept, excluded, unreviewed or deferred photos.
  Search captions, IDs, notes and tags; filter by face count, largest face area
  and image resolution. Sort by original order, face size, resolution or latest
  decision.
- “Начать просмотр” starts with unreviewed photos when viewing the whole library.
  Opening a card reviews the current filtered collection. The viewer keeps its
  navigation list stable while decisions change; the grid updates when closed.
- The counter tracks the default goal of **1,000 kept photos**, without limiting
  the number you can select.

Face boxes use the saved image coordinates. “Крупнейшее лицо” means bounding-box
area divided by full image area, not a segmentation measurement.

## Saved decisions and export

Decisions, notes and tags are stored in **`data/laion_face_reviews.sqlite3`**,
separately from downloader metadata and images. The database is Git-ignored.
Keep it when cleaning caches or moving the project: it holds your review work.
Records are scoped by resolved dataset path and original `sample_id`. Concurrent
changes to the same photo from another tab produce a conflict message instead of
silently overwriting a newer decision. Undo history belongs to the browser session;
the decisions themselves survive browser and server restarts.

“Экспорт отбора” downloads CSV or JSONL for any decision status, or the entire
collection with reviews. It exports all records of that status, independently
of search and face filters. Each record retains its original caption, IDs,
image path, nested face data and provenance; added fields are `review_decision`,
`review_note`, `review_tags`, `review_revision`, and `review_updated_at`.
CSV encodes nested faces/tags as JSON. JSONL stores them as arrays.
Exports are lists of records; they do not copy images or renumber `base_prompt_id`.

Example custom settings:

```bash
.venv/bin/python scripts/review_laion_face.py \
  --dataset data/laion_face \
  --review-db data/laion_face_reviews.sqlite3 \
  --port 8765 --goal 1000
```

`--cache-dir` changes the preview cache (default `.cache/laion_face_gallery/thumbnails`).
You can delete that cache while the server is stopped; it rebuilds on demand.
Keep the review database on a filesystem supporting SQLite file locks.

## Checks

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_review_laion_face.py' -v
```

Tests cover durable decisions, concurrent revision conflicts, CSV/JSONL exports,
unchanged source data, symlinked datasets, path boundaries, cached thumbnails and
the HTTP read/write interface.

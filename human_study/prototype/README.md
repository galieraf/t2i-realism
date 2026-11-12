# Questionnaire interface

This directory contains the original agreed interface, now connected to the
online pilot backend. English is the default, Czech is available. The layout,
instructions before Start, A/B choices and image viewer have been retained.

From the repository root:

```bash
.venv/bin/python human_study/prototype/serve.py --database /tmp/study-preview.sqlite3
```

Open `http://127.0.0.1:8080`. This is a throwaway local preview; `/tmp` is not
production storage and localhost is not a publicly shareable link.

See [the online application README](../online/README.md) for frozen sampling,
rebuilding assets, server-side persistence, repeat attempts, export and analysis.
See [deployment instructions](../online/DEPLOYMENT.md) for approved public hosting,
HTTPS, persistent disk, systemd and backup/restore.

`dist/` is no longer a standalone static survey. Assignments come from the
server API. `example_sources.json` is retained privately as historical prototype provenance.
The current v2 instruction/demo pair uses reserved prompt_v2 scene 0; participant
manifests do not expose research metadata.

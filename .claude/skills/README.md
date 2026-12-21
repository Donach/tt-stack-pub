# Skills

Claude Code skills for this repo. Each folder holds a `SKILL.md`.

| Skill | Use it to |
| --- | --- |
| [tt-model](tt-model/SKILL.md) | Serve, inspect, pull, stop and remove tt-model bundles with `tt serve <ns/name> --profile <board>` or `tt-model serve`: profiles, ports, chips, weights prefetch, caches, the docker run it composes. |
| [tt-model-publish](tt-model-publish/SKILL.md) | Push a staged bundle to Hugging Face; visibility, catalog listing (`publish`/`unpublish`), card rules, verified bundles, moving a repo. |
| [tt-bundle-authoring](tt-bundle-authoring/SKILL.md) | Build a new bundle with Nix (not `tt-model package`) so `tt serve <ns/name> --profile <board>` serves it: wire manifest, board-named profiles, image rules, checklist, this repo's gaps. |
| [tt-cli](tt-cli/SKILL.md) | Use the `tt` CLI (PyPI `tenstorrent` 1.3.1): install via uv or Nix, command map, exit codes, `--json`/`--offline`, `tt update` and golden versions, managed tools and `TT_TOOL_BIN_*`, files and env vars, how `tt serve` picks tt-inference-server, TT-Studio or tt-model. |
| [tt-host-setup](tt-host-setup/SKILL.md) | Prepare and check a TT host: tt-kmd driver, 1 GiB hugepages, firmware with tt-flash, `/dev/tenstorrent` permissions; natively with `tt update` or with this repo's `tt-host` NixOS module. |
| [tt-smi](tt-smi/SKILL.md) | Check cards and reset them safely with `tt-smi` and `tt device` (status, info, reset, top): snapshot JSON, failure messages, the reset guard. |

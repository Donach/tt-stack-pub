# Publishing images and bundles

This folder publishes the serving images (to GHCR) and the `tt serve` bundles (to Hugging Face) for every model this repo serves. One registry file, one script and one workflow do it for all models.

| File | What it does |
|---|---|
| [`targets.json`](targets.json) | One entry per model: the flake attribute of its image, its pins file and GHCR repository, the flake attribute of its bundle, the bundle check and the Hugging Face repository. |
| [`publish.py`](publish.py) | `list`, `check` (build and verify, no credentials) and `push` (check, then publish). |
| [`../.forgejo/workflows/publish.yml`](../.forgejo/workflows/publish.yml) | Runs `check` on pull requests and `push` on a `publish/<target>/<label>` tag or a manual run. |

These workflows live in `.forgejo/workflows/` and run on the project's `nix-ci` runner; a plain GitHub mirror has no runner for them. Run the same check locally with `nix shell --inputs-from . nixpkgs#python3 nixpkgs#git --command python3 -I publish/publish.py check --target qwen3.8-27b-tt`.

## The rule: native Tenstorrent CLI, built by Nix

Every target is servable with Tenstorrent's own CLI:

```bash
tt serve <namespace>/<name> --profile <board>
```

`publish.py` enforces it ([`PUBLISHING.md`](../PUBLISHING.md), rule 7). A target needs both an image and a bundle. The bundle repo name has no board label in it. Each profile is named by its board label (`p150x2`, `p300x2`, `p100`, ...) and serves that hardware, and `default_profile` names one of them. Add a profile only for a board the configuration was gated on.

## How it saves work

- The workflow runs on the regular CI runner (`nix-ci`). It needs no dedicated machine or VM.
- Every build is a Nix build. The runner gets finished builds from the cluster Nix cache and uploads new ones, so an image that production or an earlier run already built is downloaded, not rebuilt. Only a change to the pinned sources compiles anything.
- `skopeo` skips the layers the registry already has. A change to the serving files uploads only the last layer.
- `tt-model push` uploads only the bundle files that changed.
- Pull requests run the same build and pin check, so a pin mismatch shows before merge, not at publish time.

## Publish a target

1. Merge the change to `master`. The pull request's `publish` check must pass.
2. Tag the merged commit and push the tag:

   ```bash
   git tag publish/qwen3.8-27b-tt/2026-12-21 && git push origin publish/qwen3.8-27b-tt/2026-12-21
   ```

   A manual run of the workflow does the same. With `dry_run` it builds and checks only.
3. The workflow refuses a commit that is not on `master`. It pushes the image as `<repo>:<tag>` and `<repo>:<tag>-<commit12>`, checks that the pushed config digest equals the pins, then pushes the bundle and keeps its catalog listing.

The workflow needs two repository secrets: `GHCR_TOKEN` (a GitHub token with `write:packages`) and `HF_TOKEN` (a Hugging Face write token). The script reads them from the environment and never prints them.

## Rename a bundle

Add the old repo to the target's `replaces` list. The publish run takes the old name out of the community catalog; the old repo stays, so commands that use it keep working. Once, by hand, replace the old repo's README with a pointer to the new name.

## Add a model

1. Expose its image and bundle as flake packages, with a pins file and a check, like `tt-image` and `tt-bundle`.
2. Add an entry to `targets.json`.
3. Run `python3 -I publish/publish.py check --target <name>` locally, then open a pull request.

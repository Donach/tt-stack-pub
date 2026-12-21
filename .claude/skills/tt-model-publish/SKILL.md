---
name: tt-model-publish
description: Push a staged tt-model bundle to Hugging Face and control its visibility and community-catalog listing. Use for tt-model push, --repo, --public/--private, --publish, tt-model publish/unpublish, tt model publish, catalog card rules (performance, limitations), verified vs unverified bundles (tt-model verify, Tenstorrent org, tt curated list), repo tags, renaming or moving a bundle repo. Pushing or publishing changes a public Hub repo: do it only when the user asks.
---

# tt-model-publish: push, visibility, catalog

Three separate actions:

| Action | What it changes | Command |
|---|---|---|
| push | the files in the HF repo | `tt-model push <staged dir>` |
| visibility | private or public repo | `--private` / `--public` |
| publish | the `tt-model-catalog` tag on the card (the community catalog lists tagged repos) | `--publish`, or `tt-model publish <id>` |

Never push, publish, unpublish or change visibility without an explicit request from the
user. Each one changes what other people can see.

## Push

```bash
cp -rL result-bundle ./stage && chmod -R u+w ./stage   # push writes into the dir; a Nix store path is read-only
tt-model push ./stage                                  # repo = built.repo in the manifest
tt-model push ./stage --repo ns/other-name             # another repo
tt-model push ./stage --repo ns/name --private         # new repo: private is also the default
```

Rules from `cli.py` `push` and `_ensure_repo`:

- `push` accepts only a staged v5.1 directory: `tt_kernel_manifest.json` with a
  `container` block. The target is `--repo`, else `container.built.repo`.
- A **new** repo is created **private** unless you give `--public` or `--publish`.
- An **existing** repo keeps its visibility unless you give a flag. A change prints
  `! Changed visibility ...`.
- `--publish` implies `--public`. `--publish --private` is refused.
- Upload: `upload_large_folder` (hub 1.x) or `upload_folder` (hub 2.x). Only changed
  blobs upload. After the upload, files under `code/` and `image/` that the staged dir
  does not have are deleted from the repo. Other top-level files are never deleted.
- `README.md` is rewritten by every push. The card's quickstart lines (`tt serve ...`,
  `tt-model serve ...`) are rewritten to the target repo id.
- A plain push to a repo that is **already listed** keeps the listing. It re-adds the
  catalog tag after the card upload. So it applies the card check below.
- `push --private` on a listed repo makes it private and removes the listing.

## Publish (list in the catalog)

```bash
tt-model publish ns/name       # makes a private repo public, then adds the tag
tt-model unpublish ns/name     # removes the tag; the repo stays public
tt model publish ns/name -y    # tt wrapper; asks before it makes the repo public
```

A container bundle must carry non-empty `card.performance` and `card.limitations` in
the **published** manifest. Otherwise `publish`, `push --publish`, and a re-push of a listed
repo stop with exit 1 before any change. The check fails closed: an unreadable manifest
also stops it. `publish` checks before the visibility change.

For an LLM kind, `package` also warns if the performance table lacks one of these
columns: profile, ISL, OSL, concurrency, N, TTFT, prefill, decode, E2EL. This is a warning
only. A Nix-built bundle does not run `package`, so check the table yourself.

The catalog site (`tenstorrent/model-manager-site`) crawls tagged repos. A delisted repo
drops off on the next crawl.

## Verified and unverified

- A bundle is **verified** when its id is in `Tenstorrent/...`, or it is in the curated
  list that ships inside `tt` (`modelhub/community_catalog.toml`). Nothing else makes it
  verified. A tag on your own repo cannot.
- `tt-model verify ns/name` (Tenstorrent reviewers only) copies a listed, public bundle to
  `Tenstorrent/<weights repo name>`. The author repo stays listed as unverified.
- Effect on users: `tt model list` hides unverified bundles unless
  `--include-unverified`. `tt serve` asks before it serves one, and needs `--yes` in a
  script.

## Repo tags

The tags come from the card frontmatter that `render_model_card` writes:
`tt-model-cache`, `tt-model-container`, the arch, the kind, and the `hardware` label of
**every** profile. `tt-model search` and `tt model list --hw` read these tags.
`tt model list --hw X` shows a bundle when its board needs fewer chips than X on the same
arch, or the same count and both labels are multi-board (`p150x4` and `p300x2`).

## Rename or move a bundle repo

tt-model has no rename command. To move a bundle:

1. Push the same staged dir with `--repo new-ns/new-name`. The card quickstart follows.
2. Publish the new repo if the old one was listed. Unpublish the old one.
3. Change `bundle_repo` (or `repo:` in `tt-model.yaml`) so the next build records the new
   id in `built.repo`. Without this, a later `push` without `--repo` goes to the old id.
4. Update the docs and every command that names the old id.

Not verified: the Hub redirects an old repo id after a rename in the Hub UI. Do not
depend on the redirect for `tt-model` installs. Local state is keyed by repo id
(`installed.json`, `pulled/<ns>__<name>`), and the curated `tt` list names exact ids.

## Verify after a push

```bash
curl -s https://huggingface.co/api/models/ns/name | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["private"], d["tags"], d["sha"])'
curl -sL https://huggingface.co/ns/name/resolve/main/tt_kernel_manifest.json | python3 -m json.tool | head
tt-model info ns/name
tt-model search name --catalog          # listed?
```

Then serve it on the target board with `tt serve ns/name --profile <board> --port 8000`
(see the `tt-model` skill) before you announce it.

## This repo

The publish automation is on branch `ci/publish-pipeline` (`publish/publish.py`,
`publish/targets.json`). Its `push` runs the flake check, copies the bundle out of the
store, runs `tt-model push <stage> --repo <hf_repo>` without visibility flags, then
`tt-model publish` when the target has `"catalog": true`. Read
[references/publish-rules.md](references/publish-rules.md) for the edge cases.

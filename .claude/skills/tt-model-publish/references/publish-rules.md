# Publish rules: edge cases from the code

Source: pinned tt-model `cli.py` (`push`, `publish`, `unpublish`, `verify`,
`_ensure_repo`, `_refuse_a_listing_with_card_gaps`), `hub.py`, `container_manifest.py`.

## Card gate

| Route | Published card is null (old bundle) | Card misses performance or limitations |
|---|---|---|
| `tt-model publish <id>` | allowed (exempt) | refused |
| `tt-model push <dir> --publish` | refused | refused |
| plain `push` to a listed repo | refused, unless `--private` | refused, unless `--private` |
| plain `push` to an unlisted repo | allowed | allowed (warning only at `package`) |

The gate reads `container.card` in the wire manifest. It does not read `README.md`.

## Card frontmatter that the Hub validates

The Hub validates `README.md` frontmatter when the commit arrives. A bad value fails the
push after the upload.

- `card.license.id` must be a lowercase Hub licence id (`apache-2.0`, `mit`) or `other`.
- `other` needs `card.license.name`. tt-model writes it as `license_name` in slug form
  (lowercase, `[a-z0-9.-]`). `license_link` is written only beside `other`.
- `pipeline_tag` defaults to `text-generation` for the vLLM kinds.
- `base_model` defaults to the weights repo.

Retired card keys (`architecture`, `status`, `out_of_scope_use`, `risks`) still load for
one release. They fold into `description` or `limitations`.

## Visibility

- `_ensure_repo` creates a missing repo private by default.
- `publish` reads the repo visibility first. A private repo becomes public, with a
  printed warning, before the tag write.
- `unpublish` never makes a repo private.
- `set_catalog_listing` loads the live card, adds or removes only the tag, and pushes the
  card. Other frontmatter stays.

## Hub failures

- A failed tag write after a successful upload is a warning, not a failed push. Run
  `tt-model publish <id>` to repair it.
- A manifest that this tt-model cannot parse (written by a newer tt-model) stops
  `publish` with `pip install -U tt-model-manager` advice. In this repo, update the
  pinned tt-model in `tt-bundle/default.nix` instead.

## verify / unverify (Tenstorrent reviewers)

- `verify` needs the source listed and public. It copies server-side to
  `Tenstorrent/<weights repo name>`. The copy stays private until the review record and
  the listing exist.
- A name clash with an existing copy is refused. `unverify` delists the copy and keeps it.
- Two board variants of one model derive the same copy name. Plan one repo per model
  with several profiles, not one repo per board, if you want both verified.

## One repo or several

- One repo, several `serve_profiles`: one image serves every board. This is what works
  today and what `--profile <board>` selects.
- Several bundle formats in one repo (`variants/`, `tt_model_variants.json`) is a
  **proposal** in upstream `docs/multi_variant_repos.md`. It is not implemented in the
  pinned tt-model. Use separate repos for separate formats.
- `ns/name@<branch or sha>` works for `pull`, `serve` and `info`. `push` always commits to
  `main`, and the catalog reads only `main`.

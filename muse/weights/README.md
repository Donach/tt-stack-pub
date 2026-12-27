# Prepare the Muse checkpoint files

The releases use model weights obtained directly from their publishers. The
images and bundles carry no checkpoint files. Allow at least 45 GB for one
copy of the sources and both converted weights, plus space for runtime caches.
The conversion uses one GPU before serving. Run it on an idle RTX host.

On the RTX host, prepare the router's packed vision shard and the two converted
vLLM checkpoints with the Nix-pinned runtime.

```sh
nix run .#muse-weights -- --root "$PWD/weights" --side rtx --verify-source
```

For a host-network Tenstorrent image launched with `--prepared-weights`, mount
this directory read-only at `/weights` and pass `--prepared-weights /weights`.
The native Tenstorrent CLI bundle fetches the same pinned upstream weights into
its Hugging Face cache.

```sh
nix run .#muse-weights -- --root "$PWD/weights" --side tt --with-indexer --verify-source
```

The `--with-indexer` switch downloads separately licensed **noncommercial**
Lightning Indexer weights. These weights are required for the release
long-context prefill configuration. Read the upstream terms before enabling
the download. [Lightning Indexer license](https://huggingface.co/exit-the-moat/Muse-Glimmer-1.5-30B-Lightning-Indexer/blob/de8ab16092c861f49394c83889ece058cb3887c1/LICENSE)

| Path under the chosen root | Used by |
| --- | --- |
| `Muse-Glimmer-1.5-30B-INT4` | TT prefill and the RTX host's CPU vision encoder |
| `Muse-Glimmer-1.5-30B-INT4-assistant` | TT DFlash context projection and source for RTX conversion |
| `Muse-Glimmer-1.5-30B-GPTQ-maxabs` | RTX language-model-only decoder |
| `Muse-Glimmer-1.5-30B-INT4-assistant-GPTQ-hybrid` | RTX DFlash-2 assistant |
| `lightning_indexer_bf16.safetensors` | TT long-context sparse prefill |

Use `--dry-run` to print exact pins and paths. Use `--offline` to convert
previously staged inputs, or `--check` to validate the requested installation
without writing or downloading. `--verify-source` compares the source tensors
against their upstream SHA256 digests and reads the full source files. The
default conversion device is `cuda:0`. Use `--device cpu` for offline fixture
work. The preparer checks a recipe marker when reusing derived files. Use a fresh
weights root for files produced by an older recipe.

The target converts the release fractional INT4 tensors to symmetric
group-128 GPTQ using per-group maxabs scaling. It explicitly multiplies by a
rounded FP32 reciprocal to match the served CUDA scaling on CPU too. It keeps the original
tokenizer, template, adapter and output head and delegates the vision tower
to the original packed shard. The hybrid assistant follows the same quantizer
for the output projection and MLP. It restores BF16 for Q, K, V and the
context projection because the fused drafter path uses them in that format.
Both conversions keep the publisher's license and usage-policy files alongside
the derived weights.

Read-only checks confirmed the upstream revisions against the inputs used
for the tested deployment. The indexer SHA256 also matched. The reconstructed
assistant quantizer matched the live scales and codes for all 480 sampled
groups across its 20 quantized matrices. The offline suite tests both
assemblers with synthetic tensors. A full rebuild and paired hardware gate
are required before treating regenerated shards as benchmark-equivalent.

[Meta packed INT4 base](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) ·
[Meta packed INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928)

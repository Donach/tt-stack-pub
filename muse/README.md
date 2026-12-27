# Muse Glimmer 1.5 on Blackhole and RTX

This release candidate packages the Muse Glimmer 1.5 30B INT4 split serving
profile. Two cabled Blackhole P150 cards handle prefill. Four RTX 3080
10 GB cards decode with vLLM 0.32.0 and DFlash-2 at depth five. A CPU vision
renderer and encoder on the RTX host handle inline images and MP4 video.
The shared profile uses a 262,144-token context and a 48 GiB decoder
host KV tier.

## Prepare and start

1. Prepare the checkpoint files with [muse-weights](weights/README.md). The
   original packed model and assistant are pinned. The RTX copies are
   generated locally. The separately licensed Lightning Indexer is required
   for the tested long-context profile.
2. On the prefill host, use the [Tenstorrent package instructions](tt/README.md).
   The native bundle is a standalone greedy text server on this board profile.
   For the full split, use the same Nix-built OCI image with the two
   additional KV listeners as shown there.
3. On the decode host, set up the private media forward. Replace the SSH
   destination with the restricted account on the prefill host. The server
   should allow local forwarding only to its own IPv4 loopback port 18002.
   Keep the separate raw text KV listener on the private P/D link.

   ```sh
   ssh -NT -o ExitOnForwardFailure=yes \
     -L 127.0.0.1:18003:127.0.0.1:18002 media-forward@prefill-host
   ```

4. Start the services in separate terminals as the same unprivileged user.
   Set `TT_LINK_HOST` to the prefill host's address on the private link and
   `MUSE_WEIGHTS` to the absolute prepared checkpoint directory.

   ```sh
   nix run .#muse-decode -- decode --models "$MUSE_WEIGHTS"
   nix run .#muse-decode -- renderer --models "$MUSE_WEIGHTS"
   nix run .#muse-decode -- router --models "$MUSE_WEIGHTS" --tt-host "$TT_LINK_HOST"
   nix run .#muse-decode -- smoke
   ```

   The decoder and renderer listen on loopback. The router defaults to
   loopback too. If a separate gateway connects to it, set `--listen` to its
   private interface and restrict the port to that gateway. Keep the two
   KV listeners off public networks. The NixOS decode host needs the NVIDIA
   driver and nix-ld as shown in the [host example](../examples/hosts/decode-host.nix);
   the Muse commands use their own router and connector. Allow enough extra
   host RAM for the pinned 48 GiB tier, the CPU vision tower, and vLLM.
   Like the deployed profile, the launcher uses a dedicated mode-0700 directory
   in `/dev/shm` for handoffs. Both decoder and router must share it.

Use `--print` to check a launch plan without changing state or starting
processes. The decoder flags and routing ports are in
[profile.json](decode/profile.json). The smoke builds its own visual fixtures
and checks a fresh Tenstorrent import, a PNG answer, and completion of an MP4
stream with the two expected colors.

## Artifact release

Build the image and bundle with `nix build .#muse-tt-image .#muse-tt-bundle`.
Before adding the target to [publish/targets.json](../publish/targets.json),
validate the exact image and native bundle on the P150 pair. Run the split
smoke, greedy handoff parity, paired GSM8K, and long-context retrieval with
the packaged RTX sources and fully regenerated weights. Record the results
under [benchmarks/](../benchmarks/) and confirm that the tested image matches
[the candidate OCI pins](tt/pins.json). Then use the
[existing publish workflow](../publish/README.md) to check and publish the
merged release commit.

The live predecessor passed image and video requests with confirmed KV
imports. [Live smoke record](../benchmarks/muse-vision-control.json) Cardless package checks cover the release wiring. The native
container launch, the regenerated checkpoints, and the complete split using
these packages still need their own hardware gates.

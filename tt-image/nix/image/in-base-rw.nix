# in-base-rw.nix: in-base.nix plus two options for builds that must change files the image keeps
# under a read-only top-level directory (stage 3: a Python venv at its real path, /opt/venv).
#   writable = { "/opt/venv" = "/nix/store/...-rootfs/opt/venv"; ... }  guest path = host source; the source is
#              copied into the build directory and bind-mounted read-write over the guest path.
#   splitTop = [ "opt" ]  these top-level directories become a tmpfs whose children are the rootfs's
#              children, bound read-only, so writable guest paths below them (even new ones) can exist.
# in-base.nix itself is left untouched so stage 2's derivations keep their hashes.
#
# Run a script inside an unpacked OCI rootfs, from within a Nix build, with no docker.
#
# Mechanism (a): bubblewrap user-namespace "chroot" inside the Nix sandbox. The build user is
# mapped to uid/gid 0 inside, the rootfs top-level directories are bind-mounted read-only onto a
# tmpfs root (so /out, /src and /build mountpoints can be created without copying 7 GiB), /tmp
# and /build are tmpfs/writable, the network stays off (the Nix sandbox already has none).
#
# The mechanism is a parameter of this one function: replacing bwrap by a QEMU VM (vmTools) or by
# a Nix-built toolchain later changes only this file; callers keep passing {rootfs, script}.
{
  lib,
  stdenvNoCC,
  bubblewrap,
  coreutils,
}:
{
  name,
  rootfs, # store path of the unpacked image rootfs (base.nix .rootfs)
  script, # bash run inside, as uid 0 of the user namespace; $out is bind-mounted at /out
  # extra read-only inputs: { "/guest/path" = hostStorePath; }
  binds ? { },
  env ? { },
  # where the writable scratch directory appears in the guest. Some tools (CPM cache keys, __FILE__,
  # debug info) depend on the absolute path, so callers that need the old docker path pin it here.
  workdir ? "/build",
  writable ? { },
  splitTop ? [ ],
  outputs ? [ "out" ],
  # file-prefix-map for reproducibility is the caller's job (flags), not the helper's
  ...
}@args:
let
  bindArgs = lib.concatStringsSep " " (
    lib.mapAttrsToList (g: h: "--ro-bind ${h} ${g}") binds
  );
  envArgs = lib.concatStringsSep " " (
    lib.mapAttrsToList (k: v: "--setenv ${k} ${lib.escapeShellArg (toString v)}") env
  );
  wrGuests = lib.attrNames writable;
  wrCopy = lib.concatStringsSep "\n" (
    lib.imap0 (i: g: "cp -a --no-preserve=ownership ${writable.${g}} wr/${toString i}; chmod -R u+w wr/${toString i}") wrGuests
  );
  wrArgs = lib.concatStringsSep " " (lib.imap0 (i: g: "--bind $PWD/wr/${toString i} ${g}") wrGuests);
  extra = removeAttrs args [
    "writable"
    "splitTop"
    "name"
    "rootfs"
    "script"
    "binds"
    "env"
    "workdir"
  ];
in
stdenvNoCC.mkDerivation (
  {
    inherit name;
    nativeBuildInputs = [
      bubblewrap
      coreutils
    ] ++ (extra.nativeBuildInputs or [ ]);
    dontUnpack = true;
    dontFixup = true;
    passAsFile = [ "guestScript" ];
    guestScript = script;
    buildPhase = ''
      runHook preBuild
      mkdir -p $out build wr
      ${wrCopy}
      args=()
      for e in ${rootfs}/* ${rootfs}/.[!.]*; do
        [ -e "$e" ] || [ -L "$e" ] || continue
        b=$(basename "$e")
        case "$b" in dev|proc|tmp|sys|run) continue;; esac
        case " ${lib.concatStringsSep " " splitTop} " in *" $b "*)
          args+=(--tmpfs "/$b")
          for c in "$e"/* "$e"/.[!.]*; do
            [ -e "$c" ] || [ -L "$c" ] || continue
            if [ -L "$c" ]; then args+=(--symlink "$(readlink "$c")" "/$b/$(basename "$c")"); else args+=(--ro-bind "$c" "/$b/$(basename "$c")"); fi
          done
          continue;;
        esac
        if [ -L "$e" ]; then args+=(--symlink "$(readlink "$e")" "/$b"); else args+=(--ro-bind "$e" "/$b"); fi
      done
      cp "$guestScriptPath" ./guest.sh
      bwrap --unshare-user --uid 0 --gid 0 --unshare-pid --unshare-ipc --unshare-uts --die-with-parent \
        --tmpfs / "''${args[@]}" \
        --proc /proc --dev /dev --tmpfs /tmp --tmpfs /run \
        --bind $out /out --bind "$PWD/build" ${workdir} --ro-bind "$PWD/guest.sh" /guest.sh \
        --setenv HOME ${workdir} --setenv TMPDIR /tmp \
        --setenv PATH /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
        --setenv NIX_BUILD_CORES "''${NIX_BUILD_CORES:-1}" \
        ${wrArgs} ${bindArgs} ${envArgs} \
        --chdir ${workdir} \
        /bin/bash -euo pipefail /guest.sh
      runHook postBuild
    '';
    installPhase = "true";
  }
  // removeAttrs extra [ "nativeBuildInputs" ]
)

# Flake checks. Each file is a function { pkgs, lib, tt-stack-pub } that returns one derivation.
# A test file that does not exist yet is skipped, so this list can name all of them.
{ pkgs, lib, tt-stack-pub }:
let
  names = [ "tt-host" "tt-prefill" "pd-decode" "tt-bundle" "bench" "pd-unit" ];
  present = builtins.filter (n: builtins.pathExists (./. + "/${n}.nix")) names;
in
lib.genAttrs present (n: import (./. + "/${n}.nix") { inherit pkgs lib tt-stack-pub; })

{
  description = "tt-stack-pub: Tenstorrent P150a prefill + RTX 3080 decode P/D split, the published production configuration";

  # nixpkgs is the root revision production ran on 2026-12-13, when the published numbers were measured.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/a7868a727837f3c09cee2ce0ca671c76b1589fed";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
      lib = nixpkgs.lib;
      decode = import ./nix/pkgs { inherit pkgs lib; src = self; };
      ttImage = import ./tt-image/nix/image/image.nix { };
      ttBundle = import ./tt-bundle { inherit pkgs lib ttImage; };
      bench = import ./bench { inherit pkgs lib; src = self; };
      benchApp = name: { type = "app"; program = "${bench.${name}}/bin/${name}"; };
    in
    {
      packages.${system} = decode // bench // {
        tt-image = ttImage.image-serve;
        tt-bundle = ttBundle.bundle;
        tt-bundle-stub = ttBundle.bundle-stub;
        tt-cli = ttBundle.tt-cli;
        tt-model = ttBundle.tt-model;
      };

      # nix run .#bench-mixed -- --url http://<server>:<port>/v1 ...   (docs/benchmarking.md)
      apps.${system} = lib.genAttrs [ "bench-mixed" "bench-mock" "bench-table" "bench-sanitize" "bench-localmaxxing" ] benchApp;

      nixosModules = {
        tt-host = ./nix/modules/tt-host.nix;
        tt-prefill = ./nix/modules/tt-prefill.nix;
        gpu-p2p = ./nix/modules/gpu-p2p.nix;
        pd-link = ./nix/modules/pd-link.nix;
        pd-decode = ./nix/modules/pd-decode.nix;
      };

      # Two example machines: fill in addresses, disks and hardware config, then nixos-rebuild.
      nixosConfigurations = {
        example-tt-host = lib.nixosSystem {
          inherit system;
          specialArgs = { tt-stack-pub = self; };
          modules = [ ./examples/hosts/tt-host.nix ];
        };
        example-decode-host = lib.nixosSystem {
          inherit system;
          specialArgs = { tt-stack-pub = self; };
          modules = [ ./examples/hosts/decode-host.nix ];
        };
      };

      checks.${system} = import ./nix/tests { inherit pkgs lib; tt-stack-pub = self; };
    };
}

# Offline CPM source cache for the tt-metal fork at 3b31bad4 (stage-1 tree), adapted from
# nix/tt-metal-deps.nix (which targeted v0.77.0 and a different CPM mechanism).
#
# Mechanism: this tree's cmake/CPM.cmake is the upstream "CPM_SOURCE_CACHE" downloader stub, so
# instead of rewriting the tree (CPM_<NAME>_SOURCE + a replaced CPM.cmake, as the old file did) we
# build the cache directory CPM itself would have produced and point CPM_SOURCE_CACHE at it. The
# tree stays byte-identical to stage 1. A cache entry is <name>/<key>/, where <key> is CPM's own
# directory key (a hash of the CPMAddPackage arguments, or the CUSTOM_CACHE_KEY). Both the keys
# and the commit pins below were read from a real online configure of this tree (SPIKE.md Q4),
# and `compare-cache` in spike.nix diffs this derivation against that online cache.
#
# PATCHES: CPM applies them once, into the cache entry, with `patch -p1`; we do the same here,
# in the same order, so the entry is the post-patch tree CPM would have stored.
{
  lib,
  fetchFromGitHub,
  fetchurl,
  runCommand,
  gnupatch,
  gnutar,
  xz,
  # directory holding the *.patch files named below: <tt-metal tree>/third_party
  patchDir,
}:
let
  deps = {
  benchmark = { key = "17a125dc196d0eea81711f65879e8410dd54303f"; src = fetchFromGitHub { owner = "google"; repo = "benchmark"; rev = "c58e6d0710581e3a08d65c349664128a8d9a2461"; hash = "sha256-5xDg1duixLoWIuy59WT0r5ZBAvTR6RPP7YrhBYkMxc8="; }; };
  blake3 = { key = "8bd35eee8c22447e1731c536e64ff23221164611"; patches = [ "blake3_install_dir.patch" ]; src = fetchFromGitHub { owner = "BLAKE3-team"; repo = "BLAKE3"; rev = "b97a24f8754819755ef78d8016c0391c65c943c5"; hash = "sha256-Xz0LH0YpUjDishvXsW6VNK8msFlPXg08wFoSfbgws0g="; }; };
  cadical = { key = "ec8a80278e48e7274c2f1e99cfdc9e999aab9906"; patches = [ "cadical_vivify_include_tuple.patch" ]; src = fetchFromGitHub { owner = "arminbiere"; repo = "cadical"; rev = "4198d817d0dcde5b1240eefbff70b555b7df2af9"; hash = "sha256-dYRaw9DI63Nqz0IJkfQYU4y00KSfq1Xv0xZuL1G15CY="; }; };
  capnproto = { key = "48a8225b7e744e137d881c1129cd41cfc2c04be3"; patches = [ "capnproto_capture_this.patch" "capnproto_pthread.patch" ]; src = fetchFromGitHub { owner = "capnproto"; repo = "capnproto"; rev = "d135c9ca5e15219eaf131dfce1a41afdbaea9aab"; hash = "sha256-aDcn4bLZGq8915/NPPQsN5Jv8FRWd8cAspkG3078psc="; }; };
  cxxopts = { key = "dda70ad5c1afdb5368541192bace55dbcd7872e3"; src = fetchFromGitHub { owner = "jarro2783"; repo = "cxxopts"; rev = "dbf4c6a66816f6c3872b46cc6af119ad227e04e1"; hash = "sha256-2Z8DT9ihlmbiqCi8gcNzW4C5AUh4xCrpCKrGbRYcreQ="; }; };
  elfio = { key = "e273dd7e3097c96c296e1629de107793840f227d"; src = fetchFromGitHub { owner = "serge1"; repo = "ELFIO"; rev = "8ae6cec5d60495822ecd57d736f66149da9b1830"; hash = "sha256-tDRBscs2L/3gYgLQvb1+8nNxqkr8v1xBkeDXuOqShX4="; }; };
  enchantum = { key = "2fb7ab238e36c101b9848892ddb6382276b65837"; src = fetchFromGitHub { owner = "ZXShady"; repo = "enchantum"; rev = "8ca5b0eb7e7ebe0252e5bc6915083f1dd1b8294e"; hash = "sha256-q2bbNAMpNJYedekEDtTQ2qI2+GPdkTsuxAHCBaAnuTA="; }; };
  flatbuffers = { key = "2c4062bffa52fa4157b1b4deeae73395df475fda"; src = fetchFromGitHub { owner = "google"; repo = "flatbuffers"; rev = "595bf0007ab1929570c7671f091313c8fc20644e"; hash = "sha256-uE9CQnhzVgOweYLhWPn2hvzXHyBbFiFVESJ1AEM3BmA="; }; };
  fmt = { key = "69912fb6b71fcb1f7e5deca191a2bb4748c4e7b6"; src = fetchFromGitHub { owner = "fmtlib"; repo = "fmt"; rev = "123913715afeb8a437e6388b4473fcc4753e1c9a"; hash = "sha256-sUbxlYi/Aupaox3JjWFqXIjcaQa0LFjclQAOleT+FRA="; }; };
  gtest = { key = "96129d89f45386492ae46d6bb8c027bc3df5f949"; src = fetchFromGitHub { owner = "google"; repo = "googletest"; rev = "b796f7d44681514f58a683a3a71ff17c94edb0c1"; hash = "sha256-LVLEn+e7c8013pwiLzJiiIObyrlbBHYaioO/SWbItPQ="; }; };
  libdwarf = { key = "666472f4698ee5a1dc3f92b112ed4ad0a2640d8d"; src = fetchFromGitHub { owner = "davea42"; repo = "libdwarf-code"; rev = "b5ef10c9df0f494596fd9d31e19048a3ed5f28ba"; hash = "sha256-azVCzQt9oA40YACa9PkdNt0D8vWRNHXXGoSFOYNJxgA="; }; };
  libuv = { key = "2b05484ccff8fdf26b363fb50e4830b774d7eb53"; src = fetchFromGitHub { owner = "libuv"; repo = "libuv"; rev = "5152db2cbfeb5582e9c27c5ea1dba2cd9e10759b"; hash = "sha256-ayTk3qkeeAjrGj5ab7wF7vpWI8XWS1EeKKUqzaD/LY0="; }; };
  nanobind = { key = "7965351fcedc97e6ade403d51a150a266d188dc6"; src = fetchFromGitHub { owner = "wjakob"; repo = "nanobind"; rev = "86e5626728fc282637a6c338597120913dded1bb"; fetchSubmodules = true; hash = "sha256-jAg/CotM361gc+5Ymsz8jP0ddLBzrFTxCkssJKFe0NY="; }; };
  nanomsg = { key = "28cc32d5bdb6a858fe53b3ccf7e923957e53eada"; src = fetchFromGitHub { owner = "nanomsg"; repo = "nng"; rev = "29b73962b939a6fbbf6ea8d5d7680bb06d0eeb99"; hash = "sha256-E2uosZrmxO3fqwlLuu5e36P70iGj5xUlvhEb+1aSvOA="; }; };
  nlohmann_json = { key = "798e0374658476027d9723eeb67a262d0f3c8308"; src = fetchFromGitHub { owner = "nlohmann"; repo = "json"; rev = "9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03"; hash = "sha256-7F0Jon+1oWL7uqet5i1IgHX0fUw/+z0QwEcA3zs5xHg="; }; };
  protobuf = { key = "58ab18539d8c79e07c9b7c397fe9291feec4c50b"; patches = [ "protobuf_noreturn.patch" ]; src = fetchFromGitHub { owner = "protocolbuffers"; repo = "protobuf"; rev = "f0dc78d7e6e331b8c6bb2d5283e06aa26883ca7c"; hash = "sha256-VZQEFHq17UsTH5CZZOcJBKiScGV2xPJ/e6gkkVliRCU="; }; };
  "range-v3" = { key = "0_12_0_patched"; patches = [ "range-v3.patch" ]; src = fetchFromGitHub { owner = "ericniebler"; repo = "range-v3"; rev = "a81477931a8aa2ad025c6bda0609f38e09e4d7ec"; hash = "sha256-bRSX91+ROqG1C3nB9HSQaKgLzOHEFy9mrD2WW3PRBWU="; }; };
  reflect = { key = "f93e77475670eaeacf332927dfe8b50e3f3812e0"; src = fetchFromGitHub { owner = "boost-ext"; repo = "reflect"; rev = "1dbce7ae71fc1d32ad786642d9f1e1994a3efafe"; hash = "sha256-qjy5KyAm7/WeCyxMu/5QrBVjDSJPs0q/ZPyQwXp0WLA="; }; };
  "simd-everywhere" = { key = "b3b426f78574ef837b17f42e86bab88314c5e4db"; src = fetchFromGitHub { owner = "simd-everywhere"; repo = "simde"; rev = "71fd833d9666141edcd1d3c109a80e228303d8d7"; hash = "sha256-igjDHCpKXy6EbA9Mf6peL4OTVRPYTV0Y2jbgYQuWMT4="; }; };
  spdlog = { key = "b1c2586bb5c35a7929362e87f62433eb68206873"; src = fetchFromGitHub { owner = "gabime"; repo = "spdlog"; rev = "48bcf39a661a13be22666ac64db8a7f886f2637e"; hash = "sha256-9RhB4GdFjZbCIfMOWWriLAUf9DE/i/+FTXczr0pD0Vg="; }; };
  taskflow = { key = "52063f60902bfeb362fa4616b1394ab5efe30994"; src = fetchFromGitHub { owner = "taskflow"; repo = "taskflow"; rev = "7d9e85b6b2e9bf501021f857f2f3cbe43bc37c85"; hash = "sha256-q2IYhG84hPIZhuogWf6ojDG9S9ZyuJz9s14kQyIc6t0="; }; };
  ttexalens = { key = "a20f65d9ba149476c88937f984419ea3beedefce"; src = fetchFromGitHub { owner = "tenstorrent"; repo = "tt-exalens"; rev = "6f5720240b7254b25cb3d78aef81769fc12a30f9"; hash = "sha256-QX9fh4KPJEj4AQjDViPQgVW1JxOADWJk0SlASLJTUCY="; }; };
  "tt-logger" = { key = "d2339ce68562cae34cd95f3fece7fd94eb0529b7"; src = fetchFromGitHub { owner = "tenstorrent"; repo = "tt-logger"; rev = "359183f6549c65f8b1a4aee7940fa9d966c2b626"; hash = "sha256-cAQLxxwxRkRh1hwDVyDPOr3wsiC2DStUP0UMSiY0vHg="; }; };
  umd_asio = { key = "83a029aeca9a00050695989a093d0cc1fcd67ba8"; src = fetchFromGitHub { owner = "chriskohlhoff"; repo = "asio"; rev = "12e0ce9e0500bf0f247dbd1ae894272656456079"; hash = "sha256-g+ZPKBUhBGlgvce8uTkuR983unD2kbQKgoddko7x+fk="; }; };
  xtensor = { key = "0_26_0_patched"; patches = [ "xtensor.patch" ]; src = fetchFromGitHub { owner = "xtensor-stack"; repo = "xtensor"; rev = "f31d415a507b84d0097436a38293df3f56906ad1"; hash = "sha256-gAGLb5NPT4jiIpXONqY+kalxKCFKFXlNqbM79x1lTKE="; }; };
  "xtensor-blas" = { key = "0_22_0_patched"; patches = [ "xtensor-blas.patch" ]; src = fetchFromGitHub { owner = "xtensor-stack"; repo = "xtensor-blas"; rev = "894ff33d05aeb5297d5d3fde8e7591613b824de0"; hash = "sha256-Lg6MjJbZUCMqv4eSiZQrLfJy/86RWQ9P85UfeIQJ6bk="; }; };
  xtl = { key = "0_8_0_patched"; patches = [ "xtl.patch" ]; src = fetchFromGitHub { owner = "xtensor-stack"; repo = "xtl"; rev = "ef84e9f27020ad54961c99acd293d80d4b775dd3"; hash = "sha256-hhXM2fG3Yl4KeEJlOAcNPVLJjKy9vFlI63lhbmIAsT8="; }; };
  "yaml-cpp" = { key = "0_8_0_upstream_patched"; src = fetchFromGitHub { owner = "jbeder"; repo = "yaml-cpp"; rev = "2f86d13775d119edbb69af52e5f566fd65c6953b"; hash = "sha256-GtUTbEaRR3+GfVkt3t8EsqBHVffVKOl8urtQTaHozIo="; }; };
  };

  # Boost is a release tarball, not a git repo: CPM downloads and unpacks it (stripping the top
  # directory). URL and SHA256 are the literals in third_party/CMakeLists.txt.
  boostTarball = fetchurl {
    url = "https://github.com/boostorg/boost/releases/download/boost-1.86.0/boost-1.86.0-cmake.tar.xz";
    sha256 = "2c5ec5edcdff47ff55e27ed9560b0a0b94b07bd07ed9928b476150e16b0efc57";
  };
  boostKey = "1359e136761ab2d10afa1c4e21086c8d824735cd";

  # cmake/CPM.cmake downloads CPM v0.40.2 into the cache and checks CPM_HASH_SUM.
  cpmCmake = fetchurl {
    url = "https://github.com/cpm-cmake/CPM.cmake/releases/download/v0.40.2/CPM.cmake";
    sha256 = "c8cdc32c03816538ce22781ed72964dc864b2a34a310d3b7104812a5ca2d835d";
  };

  # git submodules of the fork (the stage-1 tree has them as empty directories; gitlinks in
  # sources.lock.json .fork.submodules). The llama reference submodule is Python-only, not needed.
  submodules = {
    umd = fetchFromGitHub {
      owner = "tenstorrent";
      repo = "tt-umd";
      rev = "169f35494e4d7e7aabefb0da0da3c44500dddeb0";
      hash = "sha256-G11WiGUCWObAIYPcPGTpTlcfeNfAaEK8UTHnnhEOgt4=";
    };
    tracy = fetchFromGitHub {
      owner = "tenstorrent-metal";
      repo = "tracy";
      rev = "117100515bb21d9a6b3a8f0eee50ecd91f961408";
      hash = "sha256-I8OohO1OunL84fdf/d3Q232k2HVPNnUrXBMtLcokFYY=";
    };
    tt-cluster-descriptors = fetchFromGitHub {
      owner = "tenstorrent";
      repo = "tt-cluster-descriptors";
      rev = "ac8a3b5ba3a54ad4e93cb75da3692942e5926c50";
      hash = "sha256-1FT91vjm6PRtsT9mDWzmENGB3vanU25K1nruWs/vCfo=";
    };
  };

  copyEntry =
    name: d:
    ''
      mkdir -p $out/${name}/${d.key}
      cp -r --no-preserve=mode,ownership ${d.src}/. $out/${name}/${d.key}/
      ${lib.concatMapStringsSep "\n" (p: ''
        (cd $out/${name}/${d.key} && patch -p1 --no-backup-if-mismatch < ${patchDir}/${p})
      '') (d.patches or [ ])}
    '';
in
{
  inherit deps submodules;

  cpmCache =
    runCommand "tt-metal-cpm-cache"
      {
        nativeBuildInputs = [
          gnupatch
          gnutar
          xz
        ];
      }
      ''
        mkdir -p $out/cpm $out/boost/${boostKey}
        cp ${cpmCmake} $out/cpm/CPM_0.40.2.cmake
        tar -xJf ${boostTarball} -C $out/boost/${boostKey} --strip-components=1
        ${lib.concatStringsSep "\n" (lib.mapAttrsToList copyEntry deps)}
      '';
}

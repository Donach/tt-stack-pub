# Offline checks of the tt-cli bundle (tt-bundle/): no card, no network, no docker, no tt-image build.
#   1. entrypoint unit tests: argv rewriting, --pd-decode / --host-kv-gib, RAM check, weights checks, exit codes
#   2. validate.py on the bundle built over the stub base image: tt-model reads the manifest, OCI layout and
#      digests, and the launch tt-model composes ends in the production command (configs/tt-serving.*)
#   3. the real CLIs: `tt-model serve --print` and `tt serve --dry-run` (tt-cli 1.3.1) pass the bundle options
#      through to the container argv
{ pkgs, lib, tt-stack-pub }:
let
  tb = import ../../tt-bundle { inherit pkgs lib; ttImage = null; };
  bundle = tb.bundle-stub;
  repo = (builtins.fromJSON (builtins.readFile ../../tt-bundle/release.json)).bundle_repo;
in
pkgs.runCommand "tt-bundle-check"
  {
    nativeBuildInputs = [ tb.python tb.tt-cli pkgs.gnugrep ];
    passthru = { inherit bundle; inherit (tb) tt-model tt-cli; };
  }
  ''
    export HOME=$TMPDIR/home HF_HOME=$TMPDIR/home/hf PYTHONDONTWRITEBYTECODE=1
    mkdir -p $HOME

    echo "== 1. entrypoint unit tests"
    SERVING_JSON=${bundle.serving} ENTRYPOINT=${tb.inputs.entrypoint} python -I ${tb.inputs.tests} -v

    echo "== 2. validate.py (stub base image)"
    python -I ${tb.inputs.validate} ${bundle} --configs ${tb.inputs.configs}

    echo "== 3. tt-model serve --print"
    cp -rL ${bundle} b && chmod -R u+w b
    tt-model serve --print --port 8000 b/tt_kernel_manifest.json --pd-decode=decode.example:18731 > print.txt
    cat print.txt
    grep -q -- "--publish 8000:8000" print.txt
    grep -q -- "--port 8000 --pd-decode=decode.example:18731\$" print.txt
    if grep -q -- "TT_AUXILIARY_WEIGHTS" print.txt; then echo "unexpected auxiliary weights"; exit 1; fi

    echo "== 3b. tt serve --dry-run (tt-cli -> tt-model argv)"
    COLUMNS=2000 tt serve ${repo} --port 8000 --dry-run --yes -- --pd-decode=decode.example:18731 > tt.txt 2>&1 || true
    cat tt.txt
    tr -s ' \n' ' ' < tt.txt | grep -q -- "serve ${repo} --detach --port 8000 --pd-decode=decode.example:18731"

    echo ok > $out
  ''

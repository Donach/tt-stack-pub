{
  pkgs,
  lib,
  src,
}:

# The P/D control-plane code in the directory layout that production uses.
#
# The repository keeps all files flat in pd/. Production puts them in four
# directories, and each service gets only some of them on PYTHONPATH:
#   router/     the router (PYTHONPATH of pd-router: this directory only)
#   transport/  the handoff broker and the wire format
#   connector/  the vLLM KV connector of the decode
#   guard/      prompt_guard.py alone (the vLLM --middleware of the decode;
#               the full router directory would hide other modules)
let
  layout = {
    router = [
      "adaptive.py"
      "costmodel.py"
      "kv_events.py"
      "live_check.py"
      "policy.py"
      "prompt_guard.py"
      "router.py"
      "token_log.py"
      "tokenize_hf.py"
      "tracker.py"
      "ttbreaker.py"
      "ttgate.py"
    ];
    transport = [
      "broker.py"
      "receiver.py"
      "ring.py"
      "sender.py"
      "wire.py"
    ];
    connector = [
      "bfp_unpack.py"
      "layout.py"
      "private_cpu_offload.py"
      "sources.py"
      "state_import.py"
      "tt_handoff_connector.py"
    ];
    guard = [ "prompt_guard.py" ];
  };
  copyDir =
    dir: files:
    lib.concatMapStrings (f: ''
      install -Dm644 ${src}/pd/${f} $out/${dir}/${f}
    '') files;
in
pkgs.runCommand "pd-split"
  {
    meta.description = "P/D router, handoff broker, KV connector and prompt guard, in the production layout";
  }
  ''
    ${lib.concatStrings (lib.mapAttrsToList copyDir layout)}
    # Every file in pd/ must have a place in the layout.
    for f in ${src}/pd/*.py; do
      b=$(basename "$f")
      ls $out/*/"$b" >/dev/null 2>&1 || { echo "pd-split: $b has no directory in the layout" >&2; exit 1; }
    done
  ''

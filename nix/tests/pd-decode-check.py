"""Compare the units that the pd-decode and pd-link modules generate with configs/.

    python3 pd-decode-check.py <facts.json> <configs dir>

nix/tests/pd-decode.nix writes facts.json from an evaluated NixOS system.
"""
import json
import re
import shlex
import sys

facts = json.load(open(sys.argv[1]))
configs = sys.argv[2]
errors = []


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        errors.append(what)


def env_file(path):
    out = {}
    for line in open(path):
        m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line.strip())
        if m:
            v = m.group(2)
            out[m.group(1)] = v[1:-1] if len(v) > 1 and v[0] == v[-1] == '"' else v
    return out


paths = facts["paths"]
values = {
    "PD_ROOT": paths["stateDir"],
    "TT_HOST": "192.0.2.1",
    "DECODE_HOST": "192.0.2.2",
    "RTX_PORT": "8765",
    "ROUTER_PORT": "8790",
    "PD_BROKER_PORT": "18731",
    "DRAFT_VOCAB_FILE": paths["draftVocab"],
}


def subst(x):
    if isinstance(x, str):
        for k, v in values.items():
            x = x.replace("${%s}" % k, v)
        return x
    if isinstance(x, list):
        return [subst(i) for i in x]
    if isinstance(x, dict):
        return {k: subst(v) for k, v in x.items()}
    return x


# Decode argv: vllm serve <model> + rtx-decode.args.json + --kv-transfer-config <json>.
argv = shlex.split(facts["decode"]["execStart"])
model = argv[3]
args = subst(json.load(open(configs + "/rtx-decode.args.json")))
kv = subst(json.load(open(configs + "/kv-transfer-config.json")))
check(argv[1].endswith("/bin/vllm") and argv[2] == "serve", "decode runs vllm serve")
check(model.endswith("/snapshots/cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4")
      and "models--wasifb--ThinkingCap-Qwen3.8-27B-AutoRound-W4A16" in model, "decode model is the pinned snapshot")
check(argv[4:-2] == args, "decode args equal configs/rtx-decode.args.json")
check(argv[-2] == "--kv-transfer-config" and json.loads(argv[-1]) == kv,
      "decode --kv-transfer-config equals configs/kv-transfer-config.json")

# Decode environment: every rtx-decode.env value; the two file paths point into the store.
env = facts["decode"]["environment"]
want = env_file(configs + "/rtx-decode.env")
banners = want.pop("EXPECT_BANNERS").split(",")
for k, v in want.items():
    if k == "RTXOPT_AR_Q8_SO":
        check(env.get(k) == paths["rtxopt"] + "/fi_ipc_rtx/prebuilt/pcie_ipc_comm_rtx_bw80_v3.so", k + " is in rtxopt")
    elif k == "RTXOPT_DRAFT_VOCAB_FILE":
        check(env.get(k) == paths["draftVocab"], k + " is draftVocabFile")
    else:
        check(env.get(k) == v, "decode env %s=%s" % (k, v))
check("EXPECT_BANNERS" not in env, "EXPECT_BANNERS is not given to vLLM")
check(facts["decode"]["expectBanners"] == banners, "readiness expects the EXPECT_BANNERS of configs/rtx-decode.env")
pp = env["PYTHONPATH"].split(":")
check(len(pp) == 5 and pp[0] == paths["rtxopt"] and pp[1] == paths["pdSplit"] + "/guard" and "xxhash" in pp[2]
      and pp[3:] == [paths["pdSplit"] + "/connector", paths["pdSplit"] + "/transport"],
      "decode PYTHONPATH: rtxopt, guard, xxhash, connector, transport")
check(env.get("HF_HUB_OFFLINE") == "1", "decode is offline")
check(not any("${" in v for v in env.values()), "no placeholder is left in the decode env")

# Unit order: weights and broker, then decode, then router.
d = facts["decode"]
check("pd-handoff-broker.service" in d["after"] and "pd-handoff-broker.service" in d["wants"], "decode after broker")
check("pd-decode-weights.service" in d["after"] and "pd-decode-weights.service" in d["requires"], "decode after weights")
check("pd-rtx-decode.service" in facts["broker"]["before"], "broker before decode")
check("pd-rtx-decode.service" in facts["router"]["after"], "router after decode")
check("hf download wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16 --revision cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4"
      in open(facts["weightsScript"]).read().replace("'", ""), "weights unit downloads the pinned revision")

# Broker: the broker.env values.
b = shlex.split(facts["broker"]["execStart"])
benv = env_file(configs + "/broker.env")
check(b[b.index("--port") + 1] == benv["PD_BROKER_PORT"] and b[b.index("--arena-mb") + 1] == benv["PD_ARENA_MB"]
      and b[b.index("--ranks") + 1] == benv["PD_RANKS"] and b[b.index("--name") + 1] == benv["PD_BROKER_NAME"]
      and b[-2:] == benv["PD_BROKER_ARGS"].split(), "broker args equal configs/broker.env")
bpp = facts["broker"]["pythonpath"].split(":")
check(len(bpp) == 2 and "xxhash" in bpp[0] and bpp[1] == paths["pdSplit"] + "/transport",
      "broker PYTHONPATH: xxhash, transport")

# Router: router.args.json, the router directory only, the socket.
r = shlex.split(facts["router"]["execStart"])
rargs = subst(json.load(open(configs + "/router.args.json")))
check(r[3:5] == ["--tokenizer", model] and r[5:] == rargs, "router args equal configs/router.args.json")
check(facts["router"]["pythonpath"] == paths["pdSplit"] + "/router", "router PYTHONPATH is the router directory only")
check(facts["router"]["listen"] == "0.0.0.0:8790", "router socket is 0.0.0.0:8790")
check("--token-log" not in r, "router has no --token-log")
check(r[r.index("--handoff-target") + 1] == "192.0.2.2:18731", "handoff target is decodeAddress:broker port")
check(r[r.index("--tt-url") + 1] == "http://192.0.2.1:8000", "router sends prefill to the TT host")

# Link: the broker port for the TT address only; socket buffers.
check("-i eth1 -s 192.0.2.1/32 -p tcp --dport 18731 -j nixos-fw-accept" in facts["firewall"],
      "broker port is open for the TT host only")
check(facts["sysctl"].get("net.core.rmem_max") == "268435456", "socket buffers are raised")
check(facts["nixLd"] is True, "nix-ld is enabled")

# Assertions.
check(facts["goodFailedAssertions"] == [], "a full configuration has no failed assertion")
check(any("draftVocabFile is not set" in m for m in facts["missingVocabFailedAssertions"]),
      "a configuration without draftVocabFile fails with a clear message")

# Public repository: no internal names in the generated units.
blob = json.dumps(facts)
for bad in ("10.10.0.", "192.168.", "/mnt/", "/home/"):
    check(bad not in blob, "no %r in the generated units" % bad)

if errors:
    sys.exit("%d checks failed" % len(errors))
print("all checks passed")

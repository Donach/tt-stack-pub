{
  pkgs,
  src,
}:

# A public draft-vocabulary ranking for RTXOPT_DRAFT_VOCAB_FILE.
#
# Production uses a ranking that is mixed with counts from served traffic
# (thinkingcap-freq-rank-agentic.npy). That file is not published. This
# package gives the public-corpus ranking that the TT side uses
# (tt-image/draft-vocab/build_draft_vocab.py: SlimPajama, UltraChat and
# OpenR1 text, tokenized with the ThinkingCap tokenizer). The production
# agentic ranking is a blend of this file with the traffic counts.
#
# The format is the format that rtxopt/sitecustomize.py reads: an int32 .npy
# with 65536 token ids, most frequent first, and a .json sidecar with the same
# stem that lists tokenizer.special_ids and tokenizer.eos_ids_generation_config.
#
# The draft vocabulary changes only which tokens the MTP drafter can propose.
# The target model verifies every draft, so the output does not change; the
# acceptance rate (and so the decode speed) can be lower than in production.
let
  dir = "${src}/tt-image/patches/prod-local-metal/models/demos/blackhole/qwen36/tt/draft_vocab";
in
pkgs.runCommand "draft-vocab-public"
  {
    nativeBuildInputs = [ (pkgs.python3.withPackages (ps: [ ps.numpy ])) ];
    passthru.file = "thinkingcap-freq-rank.npy";
    meta.description = "Public-corpus draft vocabulary ranking (65536 ids) for RTXOPT_DRAFT_VOCAB_FILE";
  }
  ''
    mkdir -p $out
    cp ${dir}/thinkingcap-freq-rank.npy ${dir}/thinkingcap-freq-rank.json $out/
    python3 - $out/thinkingcap-freq-rank <<'PY'
    import hashlib, json, sys
    import numpy as np
    stem = sys.argv[1]
    meta = json.load(open(stem + ".json"))
    raw = open(stem + ".npy", "rb").read()
    assert hashlib.sha256(raw).hexdigest() == meta["npy_sha256"], "npy sha256 differs from the sidecar"
    ids = np.load(stem + ".npy")
    assert ids.dtype == np.int32 and ids.shape == (meta["length"],), (ids.dtype, ids.shape)
    assert meta["length"] >= 65536, "RTXOPT_DRAFT_VOCAB=65536 needs at least 65536 ranked ids"
    vocab = meta["tokenizer"]["vocab_size_config"]
    assert 0 <= int(ids.min()) and int(ids.max()) < vocab
    assert meta["tokenizer"]["special_ids"] and meta["tokenizer"]["eos_ids_generation_config"]
    print("draft-vocab-public: %d ids, vocab %d, tokenizer sha256 %s" % (len(ids), vocab, meta["tokenizer"]["sha256"]))
    PY
  ''

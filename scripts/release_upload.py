"""Make the edited BF16 checkpoint one shard at a time and upload it to a Hugging Face model repository
in one commit, with little free disk. Runs on gpuhost. Prints only names and numbers.

Without --commit it only plans: it lists the files that it would add and delete, and does not write.
With --commit (only after the upload is approved) it:
  1. writes each edited shard to a temporary folder, hashes it, preuploads it (LFS) and deletes it,
  2. checks that the writer digest equals the expected digest, and stops before the commit if not,
  3. makes one commit that adds the new shards, the small files and the extra files, and deletes the
     repository files that the new release does not have.
Usage:
  python release_upload.py PLAN.json SRC_DIR REPO EXPECTED_WRITER_DIGEST [--extra FILE:PATH_IN_REPO ...] [--tag-old NAME] [--commit]
"""

import hashlib
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "swift4_abliteration"))
from export_bf16 import WRITER, edit, kind_of  # noqa: E402


def main():
    args = sys.argv[1:]
    commit = "--commit" in args
    args = [a for a in args if a != "--commit"]
    tag_old = None
    if "--tag-old" in args:
        i = args.index("--tag-old")
        tag_old = args[i + 1]
        del args[i : i + 2]
    extras = []
    while "--extra" in args:
        i = args.index("--extra")
        local, remote = args[i + 1].split(":", 1)
        extras.append((local, remote))
        del args[i : i + 2]
    plan_path, src, repo, expected = args
    import torch
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    from safetensors import safe_open
    from safetensors.torch import save_file

    api = HfApi()
    plan = json.load(open(plan_path))
    plan = plan.get("plan", plan)
    index = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    small = [n for n in sorted(os.listdir(src)) if os.path.isfile(os.path.join(src, n))
             and not n.endswith(".safetensors") and not n.startswith(".")]
    sub = [os.path.join(d, n) for d in sorted(os.listdir(src)) if os.path.isdir(os.path.join(src, d)) and not d.startswith(".")
           for n in sorted(os.listdir(os.path.join(src, d))) if not n.startswith(".")]
    new_files = set(shards) | set(small) | set(sub) | {r for _, r in extras}
    info = api.model_info(repo)
    old_files = {s.rfilename for s in info.siblings}
    deletes = sorted(f for f in old_files - new_files if f != ".gitattributes")
    print(json.dumps(dict(repo=repo, old_revision=info.sha, shards=len(shards), small_files=len(small) + len(sub),
                          extra=len(extras), delete=len(deletes), commit=commit)), flush=True)
    for f in deletes:
        print(json.dumps(dict(delete=f)), flush=True)
    if not commit:
        return
    if tag_old:
        api.create_tag(repo, tag=tag_old, revision=info.sha, tag_message="Earlier release, before v2")
        print(json.dumps(dict(tagged=tag_old, revision=info.sha)), flush=True)
    ops, writers, hashes = [], {}, {}
    tmp = tempfile.mkdtemp(prefix="swift4-upload-", dir=os.path.expanduser("~"))
    for shard in shards:
        tensors = {}
        with safe_open(os.path.join(src, shard), framework="pt") as f:
            meta = f.metadata()
            for key in f.keys():
                t = f.get_tensor(key)
                m = WRITER.match(key)
                if m:
                    spec = plan.get(str(int(m.group(1)))) or {}
                    w = float(spec.get(kind_of(m.group(2)), 0.0))
                    if w != 0.0:
                        t = edit(t, spec["R"] if "R" in spec else [spec["r"]], w)
                    writers[(int(m.group(1)), kind_of(m.group(2)))] = hashlib.sha256(
                        t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
                tensors[key] = t
        path = os.path.join(tmp, shard)
        save_file(tensors, path, metadata=meta)
        del tensors
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 24), b""):
                h.update(block)
        hashes[shard] = h.hexdigest()
        op = CommitOperationAdd(path_in_repo=shard, path_or_fileobj=path)
        api.preupload_lfs_files(repo, additions=[op])
        os.remove(path)
        ops.append(op)
        print(json.dumps(dict(shard=shard, uploaded=True, done=len(ops), total=len(shards))), flush=True)
    order = [(layer, kind) for layer in range(40) for kind in ("attn", "shexp", "exps")]
    digest = hashlib.sha256("".join(writers[k] for k in order).encode()).hexdigest()
    print(json.dumps(dict(writer_digest=digest, match=digest == expected)), flush=True)
    if digest != expected:
        raise SystemExit(2)
    for n in small + sub:
        ops.append(CommitOperationAdd(path_in_repo=n, path_or_fileobj=os.path.join(src, n)))
    for local, remote in extras:
        ops.append(CommitOperationAdd(path_in_repo=remote, path_or_fileobj=local))
    ops += [CommitOperationDelete(path_in_repo=f) for f in deletes]
    json.dump(dict(sha256=hashes, writer_digest=digest), open(os.path.join(tmp, "swift4_export.json"), "w"), indent=1)
    ops.append(CommitOperationAdd(path_in_repo="swift4_export.json", path_or_fileobj=os.path.join(tmp, "swift4_export.json")))
    res = api.create_commit(repo, operations=ops, commit_message="v2: per-layer abliteration (v012)")
    print(json.dumps(dict(committed=True, revision=res.oid)), flush=True)


if __name__ == "__main__":
    main()

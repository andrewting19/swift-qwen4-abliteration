"""Upload the GGUF to its own public repository. Run only after the GGUF check passes. Prints only names and numbers."""
import json, sys
from huggingface_hub import HfApi
repo, path, name = sys.argv[1:4]
api = HfApi()
if "--public" in sys.argv:
    api.update_repo_settings(repo, private=False)
    print(json.dumps(dict(repo=repo, private=False)))
    raise SystemExit
api.create_repo(repo, exist_ok=True)
if api.model_info(repo).private:
    raise SystemExit("the repository is private; make it public on purpose with --public first")
res = api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo, commit_message="IQ4_XS GGUF of v2")
if len(sys.argv) > 4 and sys.argv[4].endswith(".md"):
    api.upload_file(path_or_fileobj=sys.argv[4], path_in_repo="README.md", repo_id=repo, commit_message="Model card")
info = api.model_info(repo, files_metadata=True)
f = [s for s in info.siblings if s.rfilename == name][0]
print(json.dumps(dict(repo=repo, private=info.private, revision=info.sha, size=f.size, sha256=f.lfs.sha256 if f.lfs else None)))

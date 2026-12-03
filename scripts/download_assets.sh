#!/bin/bash
# download_assets.sh <target dir>: downloads the release assets (models, processed data, results) of v1.0 and unpacks
# them into <target dir> (-> <target dir>/models, data, results).  Needs curl and about 2 x 10 GB of free space.
# GITHUB_TOKEN is optional (only needed if the GitHub API rate limit is reached).
set -e
T=${1:?usage: download_assets.sh <target dir>}
REPO=cattt36/torque-feasible-gap-jump-vault; TAG=v1.0
mkdir -p "$T"; cd "$T"
api() { curl -fsSL ${GITHUB_TOKEN:+-H "Authorization: Bearer $GITHUB_TOKEN"} -H "Accept: application/vnd.github+json" "$@"; }
get() {  # asset name -> file (through the API, so that it also works for a private repository)
  id=$(api "https://api.github.com/repos/$REPO/releases/tags/$TAG" | python3 -c "
import json, sys
print(next(a['id'] for a in json.load(sys.stdin)['assets'] if a['name'] == sys.argv[1]))" "$1")
  curl -fL -C - ${GITHUB_TOKEN:+-H "Authorization: Bearer $GITHUB_TOKEN"} -H "Accept: application/octet-stream" \
    -o "$1" "https://api.github.com/repos/$REPO/releases/assets/$id"
}
get SHA256SUMS
for a in $(awk '{print $2}' SHA256SUMS); do
  if ! { [ -f "$a" ] && grep " $a\$" SHA256SUMS | sha256sum -c --quiet -; }; then get "$a"; fi
  grep " $a\$" SHA256SUMS | sha256sum -c -
done
for a in $(awk '{print $2}' SHA256SUMS); do tar xzf "$a" && echo "unpacked $a"; done
echo "done; the .tar.gz files can be deleted"

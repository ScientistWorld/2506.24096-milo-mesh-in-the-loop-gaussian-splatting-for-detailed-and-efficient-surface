#!/bin/bash
# Download every external artifact this environment uses.
#
# Estimated total download size: 2.0 GB (ModelNet40, Princeton, public)
# Estimated disk usage after download: 2.0 GB (the zip is read in place)
#
# ModelNet40 provides the CAD objects from which the benchmark scenes were
# rendered. The rendered input views (data/scenes/*/) and the training-split
# ground truth are committed to git, so the archive is only needed to rebuild
# scenes with scripts/build_scenes.sh. Idempotent: skips the file if present.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p data/downloads
ZIP=data/downloads/ModelNet40.zip
EXPECTED_BYTES=2039180837
if [ -f "$ZIP" ] && [ "$(stat -c %s "$ZIP")" = "$EXPECTED_BYTES" ]; then
  echo "ModelNet40.zip present"
else
  curl -L --fail -C - -o "$ZIP" https://modelnet.cs.princeton.edu/ModelNet40.zip
fi
python - <<'PY'
import zipfile
z = zipfile.ZipFile("data/downloads/ModelNet40.zip")
print("ModelNet40 entries:", len(z.namelist()))
PY

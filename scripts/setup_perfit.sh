#!/usr/bin/env bash
# Clones the authors' PerFit repo at a pinned commit and applies my fp16 / pilot patch.
# The authors' repo has no LICENSE file, so their code is NOT copied into this repository.
set -euo pipefail
PERFIT_COMMIT=a3fbd8bcd087eb85436e876042db60ab79e00101
mkdir -p third_party
if [ ! -d third_party/PerFit ]; then
  git clone https://github.com/JiahongLiu21/PerFit.git third_party/PerFit
fi
git -C third_party/PerFit checkout "$PERFIT_COMMIT"
python scripts/apply_patch.py third_party/PerFit
echo "PerFit ready at $PERFIT_COMMIT. Run training scripts with PYTHONPATH=third_party/PerFit"

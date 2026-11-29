#!/usr/bin/env bash
# Build the course submission zip: code, docs, configs, tests, the web app (no node_modules) and the small result tables.
# Never included: datasets, model weights, logs, wandb runs, caches, secrets. Weights and data are linked from the README instead.
#
#   bash scripts/make_submission_zip.sh              # builds dist/esl-pronunciation-assessment-<commit>.zip from the TRACKED files
#   bash scripts/make_submission_zip.sh --verify     # also unzips into a temp folder and runs the independent numbers audit there
#   MAX_MB=30 bash scripts/make_submission_zip.sh    # change the size limit (default 50)
#   ALLOW_DIRTY=1 bash scripts/make_submission_zip.sh   # build from the working tree with uncommitted changes (testing only)
#   OUT_DIR=/some/folder bash scripts/make_submission_zip.sh   # write the zip somewhere other than dist/
#
# Only files tracked by git go in, so the zip matches a commit. The script stops if the tree is dirty, if the zip is over the limit,
# or if anything that looks like data, weights or a secret slipped in.
set -euo pipefail
cd "$(dirname "$0")/.."

NAME="esl-pronunciation-assessment"
MAX_MB="${MAX_MB:-50}"
VERIFY=0
[ "${1:-}" = "--verify" ] && VERIFY=1

if [ -n "$(git status --porcelain)" ] && [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  echo "ERROR: uncommitted changes. Commit first (so the zip matches a commit), or run with ALLOW_DIRTY=1 for a test build." >&2
  git status --short >&2
  exit 1
fi

COMMIT="$(git rev-parse --short HEAD)"
DIRTY=""; [ -n "$(git status --porcelain)" ] && DIRTY="-dirty"
OUT_DIR="${OUT_DIR:-dist}"
mkdir -p "$OUT_DIR"
OUT="$(cd "$OUT_DIR" && pwd)/${NAME}-${COMMIT}${DIRTY}.zip"

# Tracked files minus everything that must not ship (old logs, the midterm deck, scratch folders).
EXCLUDE='^(s8_.*\.out|presentation/midterm_progress\.pptx|other/|wandb/|dist/|logs/|data/(raw|processed|external)/)'
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE" "${CHECK:-}"' EXIT
LIST="$STAGE/files.txt"
git ls-files | grep -Ev "$EXCLUDE" > "$LIST"

mkdir -p "$STAGE/$NAME"
tar -cf - -T "$LIST" | tar -xf - -C "$STAGE/$NAME"
{
  echo "commit: $(git rev-parse HEAD)${DIRTY}"
  echo "tags: $(git tag --points-at HEAD | tr '\n' ' ')"
  echo "built: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$STAGE/$NAME/SUBMISSION_COMMIT.txt"

# ---- checks on what is about to ship -------------------------------------------------------------------------------------
BAD="$(cd "$STAGE/$NAME" && find . -type f \( -iname '*.pt' -o -iname '*.pth' -o -iname '*.ckpt' -o -iname '*.safetensors' -o -iname '*.bin' \
      -o -iname '*.wav' -o -iname '*.mp3' -o -iname '*.flac' -o -iname '*.m4a' -o -iname '*.webm' -o -iname '.env' -o -iname '*.env' \
      -o -iname '.wandb_key' -o -iname '*.pem' -o -iname '*.key' \))"
if [ -n "$BAD" ]; then echo "ERROR: files that must not ship:" >&2; echo "$BAD" >&2; exit 1; fi
for f in README.md docs/REPRODUCE.md docs/model_card.md docs/methodology.md environment.yml requirements.txt results/final/numbers.json serving/stats.json; do
  [ -f "$STAGE/$NAME/$f" ] || { echo "ERROR: required file missing from the zip: $f" >&2; exit 1; }
done
if grep -q "WEIGHTS_URL" "$STAGE/$NAME/README.md"; then echo "ERROR: README still has the WEIGHTS_URL placeholder." >&2; exit 1; fi
BIG="$(cd "$STAGE/$NAME" && find . -type f -size +5M)"
if [ -n "$BIG" ]; then echo "ERROR: files over 5 MB (data or weights?):" >&2; echo "$BIG" >&2; exit 1; fi

rm -f "$OUT"
(cd "$STAGE" && zip -qr "$OUT" "$NAME")

BYTES="$(wc -c < "$OUT" | tr -d ' ')"
MB=$(( (BYTES + 1048575) / 1048576 ))
echo "built $OUT: $(wc -l < "$LIST" | tr -d ' ') files, $BYTES bytes (about ${MB} MB), commit ${COMMIT}${DIRTY}"
if [ "$MB" -gt "$MAX_MB" ]; then echo "ERROR: ${MB} MB is over the ${MAX_MB} MB limit." >&2; exit 1; fi
echo "largest files:"; (cd "$STAGE/$NAME" && find . -type f -exec wc -c {} + | sort -rn | sed -n '2,6p' | sed 's/^/  /')

# ---- optional: unzip somewhere else and check the numbers there -----------------------------------------------------
if [ "$VERIFY" = "1" ]; then
  CHECK="$(mktemp -d)"
  unzip -q "$OUT" -d "$CHECK"
  echo "verifying the unzipped copy in $CHECK/$NAME ..."
  (cd "$CHECK/$NAME" && "${PYTHON:-python3}" -m src.evaluation.audit_numbers > /tmp/submission_audit.txt && echo "  audit: $(sed -n 3p /tmp/submission_audit.txt)") \
    || { echo "ERROR: the audit failed in the unzipped copy; see /tmp/submission_audit.txt" >&2; exit 1; }
fi
echo "ok"

#!/usr/bin/env bash
# SPRT on GitHub runners: commits `test: <name>` (= <base> + patch + .github/sprt.json) on the
# one `sprt` branch, sums the shards' live pair counts, cancels the run once the LLR
# crosses a bound, and saves games + Final Summary under games/sprt. Record the decision
# afterwards with scripts/sprt_done.sh.
#   scripts/sprt_run.sh <name> <base-sha> <patch-file|-> <games> [variants] [elo0] [elo1] [tc]
#   Env: SHARDS (default 40); MIN_GAMES (no early stop before that many games); ADJ=0 turns
#   max-ply adjudication off, which any change to
#   eval magnitude needs, since the 1000 cp threshold reads each engine's own score;
#   BOOK=<plies> changes the length of each pair's random opening (default 8).
set -euo pipefail
NAME=$1 BASE=$2 PATCH=$3 GAMES=$4 VARIANTS=${5:-site} E0=${6:-0} E1=${7:-5} TC=${8:-10+0.1}
R=$(git rev-parse --show-toplevel); W="$R/../ice-sprt-branch"
# A generic-evaluator-only patch cannot change Chess, Obstocean or Pawn_Horde (their own
# evaluators), so their games are noise: force the default preset, whatever was asked.
if [ "$PATCH" != "-" ] && [ "$(python "$R/scripts/sprt_scope.py" "$PATCH")" = generic ] && [ "$VARIANTS" = site ]; then
  VARIANTS=Classical,Confined_Classical,Classical_Plus,Core,CoaIP,CoaIP_HO,CoaIP_RO,CoaIP_NO,Palace,Pawndard,Standarch,Space_Classic,Space,Knightline,Scattered_Leapers
  echo "generic-evaluator patch: variants set to the default preset (no Chess/Obstocean/Pawn_Horde)"
fi
# A GitHub call, 60 s at most (a dropped connection can hang gh for good), retried for
# GH_RETRY_S (default 30 min), so a network drop neither aborts nor freezes the watch.
ghr() {
  local o end=$(( $(date +%s) + ${GH_RETRY_S:-1800} )) n=0
  while :; do
    o=$(timeout -k 10 60 "$@" 2> /dev/null) && { [ $n = 0 ] || echo "$(date +%H:%M:%S) GitHub is back" >&2; echo "$o"; return 0; }
    n=$((n + 1))
    (( n == 1 || n % 10 == 0 )) && echo "$(date +%H:%M:%S) GitHub unreachable (try $n), retrying; the run itself goes on" >&2
    [ "$(date +%s)" -ge "$end" ] && return 1
    sleep 15
  done
}
REPO=$(ghr gh repo view --json nameWithOwner -q .nameWithOwner)
# RUN_ID=<id> reattaches to a run already pushed (after a lost watch): no commit, no push.
if [ -n "${RUN_ID:-}" ]; then
  ID=$RUN_ID; SHA=$(ghr gh run view "$ID" --json headSha -q .headSha)
else
ghr git -C "$R" fetch -q origin
if [ ! -d "$W" ]; then
  if git -C "$R" show-ref -q --verify refs/remotes/origin/sprt; then
    git -C "$R" worktree add -q -B sprt "$W" origin/sprt
  else
    git -C "$R" worktree add -q -b sprt "$W" "$BASE"
  fi
fi
cd "$W"
! git show-ref -q --verify refs/remotes/origin/sprt || git reset -q --hard origin/sprt
git merge -q --no-edit -m "merge main into sprt" "$BASE"
# The branch must be exactly main plus the test config, or results would be skewed.
if ! git diff --quiet "$BASE" HEAD -- . ':!.github/sprt.json'; then
  echo "sprt branch differs from $BASE outside .github/sprt.json; record or revert the last test first" >&2
  exit 1
fi
[ "$PATCH" = "-" ] || git apply "$PATCH"
jq -n --arg n "$NAME" --arg o "$BASE" --arg v "$VARIANTS" --arg tc "$TC" \
      --argjson g "$GAMES" --argjson e0 "$E0" --argjson e1 "$E1" --argjson sh "${SHARDS:-40}" \
      --argjson adj "${ADJ:-1000}" --argjson book "${BOOK:-8}" \
      '{name:$n, old:$o, games:$g, shards:$sh, variants:$v, tc:$tc, elo0:$e0, elo1:$e1, adjudication:$adj, book_plies:$book}' > .github/sprt.json
key() {
  { git ls-tree -r "$1" -- src Cargo.toml Cargo.lock build.rs .cargo/config.toml rust-toolchain.toml \
      | grep -v $'\tsrc/bin/'
    git ls-tree "$1" -- src/bin/sprt.rs; } | sha256sum | cut -c1-24
}
git add -A && git commit -q -m "test: $NAME"
if [ "$(key HEAD)" = "$(key "$BASE")" ]; then
  echo "null test: the patch leaves the engine source identical to $BASE; not pushing" >&2
  git reset -q --hard HEAD~1; exit 1
fi
SHA=$(git rev-parse HEAD)
# A transient network error must not leave the test commit unpushed.
for try in 1 2 3 4 5; do timeout -k 10 120 git push -q origin sprt && break; [ $try = 5 ] && exit 1; sleep 10; done
ID=""
for _ in $(seq 60); do
  ID=$(timeout -k 10 60 gh run list --branch sprt --limit 10 --json databaseId,headSha,workflowName \
       -q ".[] | select(.headSha==\"$SHA\" and .workflowName==\"SPRT remote\") | .databaseId" | head -1) || true
  [ -n "$ID" ] && break; sleep 5
done
[ -n "$ID" ] || { echo "ERROR: no run found for $SHA; reattach with RUN_ID=<id>" >&2; exit 1; }
fi
echo "run $ID  https://github.com/$REPO/actions/runs/$ID"
# Shards post pair counts as commit statuses every 3 min. Poll the run every 10 s and the
# counts every 60 s (~440 calls/h); `gh run watch` can hang without a tty. A pending shard
# whose count stops changing for STALL_S is stuck, so the run is cancelled.
STALL_S=1200
declare -A LAST_SEEN LAST_CHANGE
run_status() { GH_RETRY_S=120 ghr gh api "repos/$REPO/actions/runs/$ID" -q .status || echo unknown; }
cancel_and_wait() {
  # Sent once: GitHub refuses to cancel a finished run, and a retry would repeat the refusal.
  local end=$(( $(date +%s) + 300 ))
  timeout -k 10 60 gh api -X POST "repos/$REPO/actions/runs/$ID/cancel" > /dev/null 2>&1 || true
  until [ "$(run_status)" = completed ] || [ "$(date +%s)" -ge "$end" ]; do sleep 5; done
}
tick=0
while :; do
  [ "$(run_status)" = completed ] && break
  if (( tick % 6 == 0 )); then
    LINES=$(timeout -k 10 60 gh api "repos/$REPO/commits/$SHA/status?per_page=100"       -q '[.statuses[] | select(.context | startswith("sprt/shard-"))] | group_by(.context)
          | map(max_by(.updated_at)) | .[] | "\(.context)|\(.state)|\(.description)"' 2> /dev/null || true)
    SUM=$(awk -F'|' 'NF == 3 { split($3, c, ","); for (i = 1; i <= 5; i++) s[i] += c[i] }
          END { printf "%d,%d,%d,%d,%d", s[1], s[2], s[3], s[4], s[5] }' <<< "$LINES")
    OUT=$(python "$R/scripts/sprt_merge.py" --from-counts "$SUM" --elo0 "$E0" --elo1 "$E1")
    NOW=$(date +%s); STUCK=""
    while IFS='|' read -r CTX STATE DESC; do
      [ -n "$CTX" ] || continue
      if [ "${LAST_SEEN[$CTX]:-}" != "$DESC" ]; then LAST_SEEN[$CTX]=$DESC; LAST_CHANGE[$CTX]=$NOW; fi
      if [ "$STATE" = pending ] && [ $(( NOW - ${LAST_CHANGE[$CTX]} )) -ge $STALL_S ]; then STUCK="$STUCK $CTX"; fi
    done <<< "$LINES"
    if [ -n "$STUCK" ]; then
      echo "stalled for $((STALL_S / 60)) min:$STUCK; cancelling ($(grep '^pairs=' <<< "$OUT"))"
      cancel_and_wait; break
    fi
    # MIN_GAMES=<n> keeps a crossed bound from stopping the run before n games.
    if grep -q '^stop=true' <<< "$OUT" && [ "$(sed -n 's/^pairs=//p' <<< "$OUT")" -ge $(( ${MIN_GAMES:-0} / 2 )) ]; then
      echo "LLR bound crossed ($(grep '^llr=' <<< "$OUT"), $(grep '^pairs=' <<< "$OUT")): run cancelled"
      cancel_and_wait; break
    fi
  fi
  tick=$((tick + 1)); sleep 10
done
# Keep every game, stopped early or not: one JSON per test under games/sprt.
# A folder per watcher process: a second watcher on the same run (a lost session's, say)
# would otherwise extract into the same files ("The file exists") and wipe them.
T="$R/games/sprt/.remote_${NAME}_$$"; rm -rf "$T"
tries=0
# Parallel fetch (~8 s for 40 shards against ~23 s for gh run download, which stays the fallback).
# Both are time-boxed: gh run download can hang without a terminal and never return.
until timeout 300 python "$R/scripts/fetch_shards.py" "$REPO" "$ID" "$T" || { rm -rf "$T"; timeout 300 gh run download "$ID" -p "shard-*" -D "$T"; }; do
  rm -rf "$T"; tries=$((tries + 1))
  [ $tries -lt 60 ] || { echo "ERROR: no shard results for run $ID after $tries tries; reattach with RUN_ID=$ID" >&2; exit 2; }
  echo "shard download failed; retrying in 30s" >&2; sleep 30
done
python "$R/scripts/sprt_merge.py" --label "$NAME" --old "$BASE" --elo0 "$E0" --elo1 "$E1"   --out "$R/games/sprt/games_${NAME}_remote.json" "$T"/shard-*/shard_*.json   | tee "$R/games/sprt/summary_${NAME}_remote.txt"
rm -rf "$T"

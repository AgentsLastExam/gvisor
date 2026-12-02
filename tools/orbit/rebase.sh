#!/usr/bin/env bash
# Rebase Orbit's commits, the branch checked out (orbit), onto gVisor's newest release, then
# build runsc as Orbit's build.sh does and run gVisor's unit tests of the packages the
# commits touch. The orbit-release workflow runs it every week.
#
#   tools/orbit/rebase.sh WORKDIR
#
# Run it at the top of a full clone of the fork, with a committer identity set and a rootful
# Docker daemon, which gVisor's Makefile builds in. WORKDIR takes the Bazel cache (about
# 10 GB), the logs and summary.md, which says what it found. It exits
#   0 when the commits are on the newest release already, or once rebased they build and
#     pass, with HEAD detached at them and orbit.bundle and range-diff.txt in WORKDIR;
#   3 when a commit does not apply, with every such commit and its files in summary.md and
#     HEAD back where it was;
#   4 when the rebased commits fail to build or pass, with the log's end in summary.md;
# and anything else on another failure.
set -euo pipefail

UPSTREAM=https://github.com/gvisor/gvisor.git
# Unit test targets left out: runsc/container's boot sandboxes as root, which gVisor's own
# unit-tests target leaves out too.
EXCLUDED=(//runsc/container:all)

(( $# == 1 )) || { echo "usage: $0 WORKDIR" >&2; exit 2; }
mkdir -p "$1"
work=$(cd "$1" && pwd)
summary=$work/summary.md

# The commit of each release tag, which ls-remote gives after an annotated tag as <tag>^{}.
declare -A commit
while read -r sha ref; do
    name=${ref#refs/tags/}
    name=${name%^\{\}}
    [[ $name =~ ^release-[0-9]{8}\.[0-9]+$ ]] || continue
    [[ $ref == *'^{}' || -z ${commit[$name]-} ]] && commit[$name]=$sha
done < <(git ls-remote --tags "$UPSTREAM" 'release-*')
releases=$(printf '%s\n' "${!commit[@]}" | sort -V)
newest=$(tail -1 <<<"$releases")
base=
for name in $(tac <<<"$releases"); do
    # A release this clone lacks is no ancestor; a partial clone must not fetch it.
    if GIT_NO_LAZY_FETCH=1 git merge-base --is-ancestor "${commit[$name]}" HEAD 2>/dev/null; then
        base=$name
        break
    fi
done
[[ -n $base ]] || { echo "ERROR: HEAD is on no gVisor release" >&2; exit 1; }
if [[ $base == "$newest" ]]; then
    echo "Orbit's commits are on $newest, gVisor's newest release."
    exit 0
fi

echo ">> rebasing Orbit's commits from $base onto $newest"
git fetch --quiet --no-tags "$UPSTREAM" "refs/tags/$newest:refs/tags/$newest"
start=$(git symbolic-ref --quiet --short HEAD || git rev-parse HEAD)
# The last commit, which holds the fork's whole .github/ in place of gVisor's.
orbit=$(git rev-parse HEAD)
conflicts=()
rebasing() { [[ -d $(git rev-parse --git-path rebase-merge) ]]; }
if ! git rebase --onto "$newest" "${commit[$base]}" "$orbit" >"$work/rebase.log" 2>&1; then
    rebasing || { cat "$work/rebase.log" >&2; exit 1; }
    while rebasing; do
        mapfile -t files < <(git diff --name-only --diff-filter=U)
        (( ${#files[@]} )) || { cat "$work/rebase.log" >&2; git rebase --abort; exit 1; }
        # gVisor changed a .github/ file the last commit replaces: the fork's stands.
        if [[ $(git rev-parse REBASE_HEAD) == "$orbit" ]] \
            && ! printf '%s\n' "${files[@]}" | grep -qv '^\.github/'; then
            for file in "${files[@]}"; do
                if git cat-file -e "REBASE_HEAD:$file" 2>/dev/null; then
                    git checkout --quiet REBASE_HEAD -- "$file"
                else
                    git rm --quiet -- "$file"
                fi
            done
            GIT_EDITOR=true git rebase --continue >>"$work/rebase.log" 2>&1 || true
            continue
        fi
        conflicts+=("- $(git log -1 --format='%h %s' REBASE_HEAD): ${files[*]}")
        git rebase --skip >>"$work/rebase.log" 2>&1 || true
    done
fi
if (( ${#conflicts[@]} )); then
    git checkout --quiet "$start"
    {
        echo "Orbit's commits on $base do not all apply to gVisor $newest. These conflict,"
        echo "each tried on the others that applied, with the files that conflict:"
        echo
        printf '%s\n' "${conflicts[@]}"
    } | tee "$summary"
    exit 3
fi
# gVisor's .github/ files that are new in the release go too.
mapfile -t stray < <(comm -13 <(git ls-tree -r --name-only "$orbit" -- .github | sort) \
    <(git ls-files .github | sort))
if (( ${#stray[@]} )); then
    git rm --quiet -- "${stray[@]}"
    git commit --quiet --amend --no-edit
fi
git range-diff --no-color "${commit[$base]}..$orbit" "$newest..HEAD" >"$work/range-diff.txt"
git bundle create --quiet "$work/orbit.bundle" "$newest..HEAD"

arch=$(uname -m)
options="--config=$arch --compilation_mode=opt"
mapfile -t targets < <(git diff --name-only "$newest" HEAD -- '*.go' | xargs -r -n 1 dirname \
    | sort -u | while read -r dir; do [[ ! -e $dir/BUILD ]] || echo "//$dir:all"; done)
cleanup() {
    make bazel-shutdown >/dev/null 2>&1 || true
    # gVisor's Makefile leaves the container it commits its builder image from.
    docker rm -f "gvisor-builder-$(tools/compat/realpath.py . | md5sum | cut -c1-8)-$arch" \
        >/dev/null 2>&1 || true
}
trap cleanup EXIT
failed() {
    {
        echo "Orbit's commits, rebased from $base onto gVisor $newest, fail to $1:"
        echo
        echo '```'
        tail -40 "$2"
        echo '```'
    } | tee "$summary"
    exit 4
}
echo ">> building runsc"
make BAZEL_CACHE="$work/bazel-cache" BAZEL_OPTIONS="$options" \
    build TARGETS=//debian:gvisor-release-tar-bz2 2>&1 | tee "$work/build.log" \
    || failed build "$work/build.log"
echo ">> testing ${targets[*]}"
: >"$work/test.log"
# A test that flakes upstream too gets three attempts.
tests="--test_tag_filters=-nogo,-requires-kvm --build_tag_filters=-network_plugins"
tests+=" --flaky_test_attempts=3"
(( ${#targets[@]} == 0 )) || make BAZEL_CACHE="$work/bazel-cache" BAZEL_OPTIONS="$options" \
    test OPTIONS="$tests" TARGETS="${targets[*]} ${EXCLUDED[*]/#/-}" 2>&1 | tee "$work/test.log" \
    || failed "pass gVisor's unit tests" "$work/test.log"

{
    echo "Orbit's commits, rebased from $base onto gVisor $newest, build and pass gVisor's unit"
    echo "tests of the packages they touch:"
    echo
    git log --reverse --format='- %h %s' "$newest..HEAD"
    echo
    echo "Tests: \`bazel test\` of ${targets[*]}; excluded: ${EXCLUDED[*]:-none}."
    echo
    echo '```'
    grep -E '^(//.* (PASSED|FAILED|FLAKY|TIMEOUT|NO STATUS|SKIPPED) |Executed )' "$work/test.log" \
        || true
    echo '```'
} | tee "$summary"
echo ">> HEAD is $(git rev-parse HEAD)"

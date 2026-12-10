#!/usr/bin/env bash
# Personal Thead container only: source copies are not bind-mounted.
# Do not bypass runtime_guard.verify_source_manifest or copy model/data/output files.
fengwu_sync_thead_source() {
  local source_root="$1" container="$2" target_root="$3"
  [[ "$container" == "yl-fengwu-pingtou" ]] || {
    echo "ERROR: source synchronization is restricted to the personal Thead container" >&2; return 2;
  }
  case "$source_root" in
    /mnt/cpfs/yanglei/FengWu/networks|/mnt/cpfs/yanglei/FengWu_train) ;;
    *) echo "ERROR: unsupported personal source directory: $source_root" >&2; return 2 ;;
  esac
  [[ "$target_root" == "$source_root" ]] || {
    echo "ERROR: Thead uses the same /mnt/cpfs/yanglei path inside the container" >&2; return 2;
  }
  docker exec "$container" test -d "$target_root" || {
    echo "ERROR: container cpfs directory is not prepared: $target_root" >&2; return 2;
  }
  local work inventory processes
  mkdir -p /mnt/cpfs/yanglei/TempFile/launcher_source_sync
  work="$(mktemp -d /mnt/cpfs/yanglei/TempFile/launcher_source_sync/check_XXXXXXXX)"
  inventory="$work/files.list"
  (
    cd "$source_root"
    find . -type d \( -name .git -o -name __pycache__ -o -name vendor \
      -o -name TempFile -o -name logs -o -name debug_results \
      -o -name deploy_results -o -name fengwu_era5 -o -name era5 \
      -o -name 202301 \) -prune -o -type f \
      \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.yml' \) -print0 \
      | LC_ALL=C sort -z > "$inventory"
    [[ -s "$inventory" ]]
    xargs -0 sha256sum < "$inventory" > "$work/manifest.sha256"
  )
  if docker exec -i -w "$target_root" "$container" sha256sum -c - \
       < "$work/manifest.sha256" > "$work/container_check.txt" 2>&1; then
    echo "[SourceSync] Thead cpfs source already matches host"
    return 0
  fi
  # Never overwrite source while a model job in this personal container is running.
  processes="$(docker top "$container" -eo pid,args)" || {
    echo "ERROR: cannot verify personal container processes; synchronization refused" >&2; return 2;
  }
  if printf '%s\n' "$processes" | tail -n +2 | \
       grep -Eq '(^|[ /])(python([0-9.]*)?|torchrun)([[:space:]]|$)|run_train[.]sh|run_fengwu[.]py'; then
    echo "ERROR: source differs and a personal model/Python job is running; synchronization refused" >&2
    echo "Mismatch evidence: $work/container_check.txt" >&2
    return 2
  fi
  # Preserve the previous container source, but never archive dataset/model/output files.
  docker exec "$container" bash -c '
    set -euo pipefail
    cd "$1"
    find . -type d \( -name .git -o -name __pycache__ -o -name vendor \
      -o -name TempFile -o -name logs -o -name debug_results \
      -o -name deploy_results -o -name fengwu_era5 -o -name era5 \
      -o -name 202301 \) -prune -o -type f \
      \( -name "*.py" -o -name "*.sh" -o -name "*.yaml" -o -name "*.yml" \) -print0 \
      | tar --null -T - -cf -
  ' bash "$target_root" > "$work/container_source_before.tgz"
  (
    cd "$source_root"
    tar --null -T "$inventory" -cf -
  ) | docker exec -i "$container" tar -xf - -C "$target_root"
  docker exec -i -w "$target_root" "$container" sha256sum -c - \
    < "$work/manifest.sha256" > "$work/container_after.txt" 2>&1
  echo "[SourceSync] synchronized source only; FlagGems/checkpoint/data unchanged; evidence=$work"
}

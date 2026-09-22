#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

REGISTRY_URL=${REGISTRY_URL:-https://crates.io}
PUBLISH_DELAY=${PUBLISH_DELAY:-30}
POLL_INTERVAL=${POLL_INTERVAL:-15}
POLL_TIMEOUT=${POLL_TIMEOUT:-600}
MAX_RETRIES=${MAX_RETRIES:-6}
DRY_RUN=${DRY_RUN:-0}

VERSION=${VERSION:-$(sed -n 's/^version = "\([^"]*\)"$/\1/p' Cargo.toml | head -n 1)}
if [[ -z "$VERSION" ]]; then
    echo "Could not determine workspace version from Cargo.toml" >&2
    exit 1
fi
USER_AGENT="${USER_AGENT:-quickrs-publish/$VERSION (https://github.com/eugenehp/quickjs-rs)}"

packages=(
    quickrs-core
    quickrs-libc
    quickrs-capi
    quickrs
    quickrs-test
)

log() {
    printf '[publish] %s\n' "$*"
}

crate_url() {
    printf '%s/api/v1/crates/%s/%s' "$REGISTRY_URL" "$1" "$VERSION"
}

crate_is_available() {
    curl --silent --show-error --fail --location \
        --user-agent "$USER_AGENT" \
        --retry 2 --retry-delay 2 --connect-timeout 10 \
        "$(crate_url "$1")" >/dev/null
}

wait_for_crate() {
    local package=$1
    local elapsed=0

    log "Waiting for $package $VERSION to be visible on $REGISTRY_URL"
    while ! crate_is_available "$package"; do
        if (( elapsed >= POLL_TIMEOUT )); then
            echo "Timed out waiting for $package $VERSION to appear on the registry" >&2
            return 1
        fi
        sleep "$POLL_INTERVAL"
        elapsed=$((elapsed + POLL_INTERVAL))
    done
}

publish_package() {
    local package=$1
    local attempt=1
    local output
    local delay=$PUBLISH_DELAY

    if crate_is_available "$package"; then
        log "$package $VERSION is already published; skipping"
        return 0
    fi

    if [[ "$DRY_RUN" == 1 ]]; then
        log "Dry run: cargo publish -p $package --dry-run"
        cargo publish -p "$package" --dry-run
        return 0
    fi

    while (( attempt <= MAX_RETRIES )); do
        log "Publishing $package $VERSION (attempt $attempt/$MAX_RETRIES)"
        if output=$(cargo publish -p "$package" 2>&1); then
            printf '%s\n' "$output"
            wait_for_crate "$package"
            log "Waiting ${PUBLISH_DELAY}s before the next upload"
            sleep "$PUBLISH_DELAY"
            return 0
        fi

        printf '%s\n' "$output" >&2
        if [[ "$output" != *"429"* && "$output" != *"Too Many Requests"* && "$output" != *"rate limit"* ]]; then
            echo "Publishing $package failed for a non-rate-limit reason" >&2
            return 1
        fi

        if (( attempt == MAX_RETRIES )); then
            break
        fi
        log "Registry rate limit hit; retrying in ${delay}s"
        sleep "$delay"
        delay=$((delay * 2))
        attempt=$((attempt + 1))
    done

    echo "Publishing $package failed after $MAX_RETRIES attempts" >&2
    return 1
}

log "Publishing version $VERSION in dependency order"
for package in "${packages[@]}"; do
    publish_package "$package"
done
log "All packages are published at version $VERSION"

#!/usr/bin/env bash
# three.js for the live client (rt/live_client.html), served by rt/live.py from vendor/three: the car usually has
# no internet. Run once with internet. Without it the server redirects the browser to the jsDelivr CDN.
set -euo pipefail
VER="${THREE_VERSION:-0.180.0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
curl -fsSL "https://registry.npmjs.org/three/-/three-${VER}.tgz" -o "$TMP/three.tgz"
tar -xzf "$TMP/three.tgz" -C "$TMP"
rm -rf "$ROOT/vendor/three"
mkdir -p "$ROOT/vendor/three/build" "$ROOT/vendor/three/examples"
cp "$TMP/package/build/three.module.min.js" "$TMP/package/build/three.core.min.js" "$ROOT/vendor/three/build/"
cp -r "$TMP/package/examples/jsm" "$ROOT/vendor/three/examples/"
cp "$TMP/package/LICENSE" "$ROOT/vendor/three/"
echo "three.js ${VER} -> vendor/three ($(du -sh "$ROOT/vendor/three" | cut -f1))"

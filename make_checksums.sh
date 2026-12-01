#!/usr/bin/env bash
# Regenerate checksums.sha256 over the release files.
cd "$(dirname "$0")"
find . -type f ! -path './.git/*' ! -name '.gitattributes' ! -name checksums.sha256 ! -name '.DS_Store' -print0 \
  | sort -z | xargs -0 shasum -a 256 > checksums.sha256
echo "$(wc -l < checksums.sha256) files checksummed"

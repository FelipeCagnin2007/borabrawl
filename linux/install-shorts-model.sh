#!/usr/bin/env bash
set -euo pipefail
umask 077

data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/borabrawl"
version=v0.40.18
digest=b82649006cb5b54ed1237fa2d1a26a7f939a4fd03150033759acbff7ff315adf
asset=ollama-linux-amd64.tar.zst
model=qwen3:1.7b

if [[ $# -gt 1 || $(uname -m) != x86_64 ]]; then
    echo 'Uso em Linux x86_64: bash linux/install-shorts-model.sh [arquivo oficial .tar.zst]' >&2
    exit 2
fi
if [[ ! -x "$data_dir/ollama/bin/ollama" ]]; then
    mkdir -p -- "$data_dir"
    staging=$(mktemp -d "$data_dir/.ollama.XXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    archive="${1:-$staging/$asset}"
    if [[ $# -eq 0 ]]; then
        curl --fail --location --silent --show-error --retry 2 --connect-timeout 15 \
            -o "$archive" "https://github.com/ollama/ollama/releases/download/$version/$asset"
    fi
    printf '%s  %s\n' "$digest" "$archive" | sha256sum --check -
    mkdir -- "$staging/ollama"
    tar --zstd --extract --file="$archive" --directory="$staging/ollama" --wildcards \
        --no-wildcards-match-slash 'bin/ollama' 'lib/ollama/llama-server' 'lib/ollama/*.so*'
    mv -T -- "$staging/ollama" "$data_dir/ollama"
fi
systemctl --user start borabrawl-shorts-model.service
for ((i = 0; i < 20; i++)); do
    if curl --fail --silent --max-time 2 http://127.0.0.1:11439/api/version >/dev/null; then
        OLLAMA_HOST=127.0.0.1:11439 "$data_dir/ollama/bin/ollama" pull "$model"
        exit 0
    fi
    sleep 1
done
echo 'O Ollama do BoraBrawl não iniciou. Confira borabrawl-shorts-model.service.' >&2
exit 1

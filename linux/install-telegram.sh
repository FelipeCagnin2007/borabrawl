#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(dirname -- "$here")
config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/borabrawl"
state_dir="${XDG_STATE_HOME:-$HOME/.local/state}/borabrawl"
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
python="${XDG_DATA_HOME:-$HOME/.local/share}/borabrawl/venv/bin/python"

unit_arg() {
    local value=${1//\\/\\\\}
    value=${value//\"/\\\"}
    printf '"%s"' "${value//%/%%}"
}

install -d "$unit_dir"
cat > "$unit_dir/borabrawl-telegram.service" <<EOF
[Unit]
Description=Controle do BoraBrawl pelo Telegram
After=network.target

[Service]
WorkingDirectory=${repo//%/%%}/app
ExecStart=$(unit_arg "$python") -B -u -m borabrawl_web.telegram_panel --config-dir $(unit_arg "$config_dir") --state-dir $(unit_arg "$state_dir") --launcher $(unit_arg "$here/bora-brawl")
UMask=0077
Nice=10
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
chmod 644 "$unit_dir/borabrawl-telegram.service"
systemctl --user daemon-reload
systemctl --user enable --now borabrawl-telegram.service

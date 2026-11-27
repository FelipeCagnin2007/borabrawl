#!/usr/bin/env bash
set -euo pipefail
umask 077

target=${1:-}
shell_key=${2:-$HOME/.ssh/ubuntu-shell_ed25519}
if [[ ! "$target" =~ ^[a-zA-Z0-9_.-]+@[a-zA-Z0-9_.-]+$ ]]; then
    echo 'Uso: install-mac.sh usuario@dell-no-tailscale [chave-do-shell]' >&2
    exit 2
fi
mkdir -p "$HOME/.ssh"
private="$HOME/.ssh/borabrawl-web_ed25519"
profile="$HOME/.ssh/borabrawl-web.conf"
ssh_config="$HOME/.ssh/config"
for path in "$private" "$private.pub" "$profile" "$ssh_config"; do
    if [[ -L "$path" ]]; then
        echo "O caminho $path é um link. Configure o túnel manualmente." >&2
        exit 1
    fi
done
if [[ ! -f "$private" ]]; then
    ssh-keygen -q -t ed25519 -N '' -C borabrawl-web -f "$private"
fi
if [[ ! -f "$private.pub" ]]; then
    ssh-keygen -y -f "$private" > "$private.pub"
fi

ssh -T -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -i "$shell_key" "$target" \
    '"$HOME/.local/bin/autorizar-borabrawl-web"' < "$private.pub"

user=${target%@*}
host=${target#*@}
cat > "$profile" <<EOF
Host borabrawl-web
  HostName $host
  User $user
  IdentityFile ~/.ssh/borabrawl-web_ed25519
  IdentitiesOnly yes
  StrictHostKeyChecking yes
  ExitOnForwardFailure yes
  ServerAliveInterval 15
  ServerAliveCountMax 3
  LocalForward 127.0.0.1:8765 127.0.0.1:8765
EOF
include='Include ~/.ssh/borabrawl-web.conf'
if ! grep -Fxq "$include" "$ssh_config" 2>/dev/null; then
    temporary=$(mktemp "$HOME/.ssh/borabrawl-config.XXXXXXXX")
    trap 'rm -f -- "$temporary"' EXIT
    printf '%s\n' "$include" > "$temporary"
    if [[ -f "$ssh_config" ]]; then cat "$ssh_config" >> "$temporary"; fi
    mv -f -- "$temporary" "$ssh_config"
fi
echo 'No Mac, execute ssh -NT borabrawl-web e abra http://127.0.0.1:8765.'

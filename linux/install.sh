#!/usr/bin/env bash
set -euo pipefail
umask 077

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(dirname -- "$here")
bin_dir="$HOME/.local/bin"
config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/borabrawl"
data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/borabrawl"
state_dir="${XDG_STATE_HOME:-$HOME/.local/state}/borabrawl"
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
venv="$data_dir/venv"
audio_helper="$data_dir/live-audio.jar"
services_only=false
if [[ ${1:-} == --services-only ]]; then
    services_only=true
    shift
fi

if [[ $# -gt 1 ]]; then
    echo 'Uso: linux/install.sh [--services-only] [serial-usb]' >&2
    exit 2
fi
if [[ ! -x /usr/bin/adb ]]; then
    echo 'Instale o pacote adb do Ubuntu para habilitar a conexão USB.' >&2
    exit 1
fi
if [[ $# -eq 1 ]]; then
    serial=$1
elif [[ -f "$config_dir/device.env" ]]; then
    serial=$(sed -n 's/^BORABRAWL_ADB_SERIAL=//p' "$config_dir/device.env")
else
    mapfile -t devices < <(/usr/bin/adb devices -l | awk '$2 == "device" && /[[:space:]]usb:/ { print $1 }')
    if [[ ${#devices[@]} -ne 1 ]]; then
        echo 'Conecte e autorize um único Android por USB ou informe o serial explicitamente.' >&2
        exit 1
    fi
    serial=${devices[0]}
fi
if [[ ! "$serial" =~ ^[a-zA-Z0-9_.-]+$ ]]; then
    echo 'Serial USB inválido.' >&2
    exit 1
fi

mkdir -p -- "$bin_dir" "$config_dir" "$data_dir" "$state_dir" "$unit_dir"
if $services_only; then
    "$venv/bin/python" -B -c 'import adbutils, aiohttp, cv2, optuna'
else
    command -v uv >/dev/null
    if [[ ! -x "$venv/bin/python" ]]; then
        uv venv --python 3.12 "$venv"
    fi
    uv pip install --python "$venv/bin/python" --index https://download.pytorch.org/whl/cpu \
        'torch==2.9.1+cpu' 'torchvision==0.24.1+cpu'
    uv pip install --python "$venv/bin/python" --requirement "$here/requirements.txt" \
        --requirement "$here/requirements-training.txt"
    "$venv/bin/python" -B -c 'import easyocr; easyocr.Reader(["en"], gpu=False, verbose=False)'
fi

android_sdk="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
android_jar=$(printf '%s\n' "$android_sdk"/platforms/android-*/android.jar | sort -V | tail -n 1)
d8=$(printf '%s\n' "$android_sdk"/build-tools/*/d8 | sort -V | tail -n 1)
if ! $services_only && command -v javac >/dev/null && [[ -x "$d8" && -f "$android_jar" ]]; then
    audio_build=$(mktemp -d "$data_dir/.live-audio.XXXXXX")
    trap 'rm -rf -- "$audio_build"' EXIT
    javac --release 11 -cp "$android_jar" -d "$audio_build" "$here/LiveAudio.java"
    "$d8" --min-api 30 --lib "$android_jar" --output "$audio_build/live-audio.jar" \
        "$audio_build/borabrawl/audio/LiveAudio.class"
    install -m 600 "$audio_build/live-audio.jar" "$audio_helper"
elif [[ ! -f "$audio_helper" ]]; then
    echo 'A live com áudio precisa de um JDK e do Android SDK com Platform e Build Tools.' >&2
fi

printf 'BORABRAWL_ADB_SERIAL=%s\n' "$serial" > "$config_dir/device.env"
install -m 755 "$here/bora-brawl" "$here/chega-brawl" "$here/autorizar-borabrawl-web" "$bin_dir/"

unit_path() {
    local value=${1//\\/\\\\}
    value=${value//\"/\\\"}
    printf '"%s"' "${value//%/%%}"
}

cat > "$unit_dir/borabrawl.service" <<EOF
[Unit]
Description=BoraBrawl com painel web e Android USB
Conflicts=borabrawl-circuit.service

[Service]
Type=notify
WorkingDirectory=${repo//%/%%}/app
ExecStart=$(unit_path "$venv/bin/python") -B -u -m borabrawl_web --dashboard --state-dir $(unit_path "$state_dir/circuit-top3")
EnvironmentFile=${config_dir//%/%%}/device.env
Environment=OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 BORABRAWL_ONNX_THREADS=4
UnsetEnvironment=DISPLAY WAYLAND_DISPLAY
UMask=0077
KillMode=mixed
TimeoutStartSec=25
TimeoutStopSec=30
EOF
chmod 644 "$unit_dir/borabrawl.service"

cat > "$unit_dir/borabrawl-circuit.service" <<EOF
[Unit]
Description=Circuito Top 3 do BoraBrawl no Samsung
Conflicts=borabrawl.service
Wants=borabrawl-training.service

[Service]
Type=notify
WorkingDirectory=${repo//%/%%}/app
ExecStart=$(unit_path "$venv/bin/python") -B -u -m borabrawl_web --dashboard --circuit --state-dir $(unit_path "$state_dir/circuit-top3")
Restart=on-failure
RestartSec=5
EnvironmentFile=${config_dir//%/%%}/device.env
EnvironmentFile=-${config_dir//%/%%}/circuit.env
Environment=OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 BORABRAWL_ONNX_THREADS=4
UnsetEnvironment=DISPLAY WAYLAND_DISPLAY
UMask=0077
KillMode=mixed
TimeoutStartSec=25
TimeoutStopSec=30
EOF
chmod 644 "$unit_dir/borabrawl-circuit.service"

cat > "$unit_dir/borabrawl-training.service" <<EOF
[Unit]
Description=Treinador offline do BoraBrawl

[Service]
Type=simple
WorkingDirectory=${repo//%/%%}/app
ExecStart=$(unit_path "$venv/bin/python") -B -u -m borabrawl_web.trainer --state-dir $(unit_path "$state_dir/circuit-top3")
Environment=OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
UnsetEnvironment=DISPLAY WAYLAND_DISPLAY
Nice=6
CPUWeight=15
IOWeight=20
MemoryHigh=1800M
MemoryMax=2500M
UMask=0077
Restart=on-failure
RestartSec=5
KillMode=mixed
TimeoutStopSec=8
EOF
chmod 644 "$unit_dir/borabrawl-training.service"

cat > "$unit_dir/borabrawl-live.service" <<EOF
[Unit]
Description=Transmissão do BoraBrawl para o YouTube
Wants=borabrawl-shorts.service

[Service]
Type=notify
WorkingDirectory=${repo//%/%%}/app
ExecStart=$(unit_path "$venv/bin/python") -B -u -m borabrawl_web.live --key-file $(unit_path "$config_dir/youtube-stream-key") --audio-helper $(unit_path "$audio_helper") --state-dir $(unit_path "$state_dir")
ExecStopPost=$(unit_path "$venv/bin/python") -B -u -m borabrawl_web.live --restore-audio --audio-helper $(unit_path "$audio_helper") --state-dir $(unit_path "$state_dir")
EnvironmentFile=${config_dir//%/%%}/device.env
EnvironmentFile=-${config_dir//%/%%}/live.env
Environment=OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
UnsetEnvironment=DISPLAY WAYLAND_DISPLAY
UMask=0077
KillMode=mixed
TimeoutStartSec=40
TimeoutStopSec=18
EOF
chmod 644 "$unit_dir/borabrawl-live.service"

cat > "$unit_dir/borabrawl-shorts.service" <<EOF
[Unit]
Description=Seleção e publicação de Shorts do BoraBrawl
Wants=borabrawl-shorts-model.service

[Service]
Type=simple
WorkingDirectory=${repo//%/%%}/app
ExecStart=$(unit_path "$venv/bin/python") -B -u -m borabrawl_web.shorts --state-dir $(unit_path "$state_dir") --config-dir $(unit_path "$config_dir")
RuntimeDirectory=borabrawl-shorts
RuntimeDirectoryMode=0700
Nice=12
CPUQuota=90%
CPUWeight=10
IOWeight=10
MemoryMax=550M
UMask=0077
Restart=on-failure
RestartSec=5
TimeoutStopSec=10
EOF
chmod 644 "$unit_dir/borabrawl-shorts.service"

cat > "$unit_dir/borabrawl-shorts-model.service" <<EOF
[Unit]
Description=Ollama local para os textos do BoraBrawl
ConditionPathIsExecutable=$data_dir/ollama/bin/ollama
PartOf=borabrawl-shorts.service

[Service]
ExecStart=$(unit_path "$data_dir/ollama/bin/ollama") serve
Environment=OLLAMA_HOST=127.0.0.1:11439 OLLAMA_NO_CLOUD=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1
Environment=$(unit_path "OLLAMA_MODELS=$data_dir/ollama-models")
Nice=12
CPUQuota=90%
CPUWeight=10
MemoryMax=3G
UMask=0077
EOF
chmod 644 "$unit_dir/borabrawl-shorts-model.service"

cat > "$unit_dir/borabrawl-operations.service" <<EOF
[Unit]
Description=Alertas e backup do BoraBrawl

[Service]
Type=oneshot
WorkingDirectory=${repo//%/%%}/app
ExecStart=$(unit_path "$venv/bin/python") -B -m borabrawl_web.operations --state-dir $(unit_path "$state_dir") --config-dir $(unit_path "$config_dir") --repo $(unit_path "$repo") tick
Nice=12
CPUWeight=10
IOWeight=10
UMask=0077
TimeoutStartSec=160
EOF
chmod 644 "$unit_dir/borabrawl-operations.service"

cat > "$unit_dir/borabrawl-operations.timer" <<'EOF'
[Unit]
Description=Verifica alertas e backups do BoraBrawl

[Timer]
OnStartupSec=1min
OnUnitInactiveSec=30s
AccuracySec=5s

[Install]
WantedBy=timers.target
EOF
chmod 644 "$unit_dir/borabrawl-operations.timer"

cat > "$unit_dir/borabrawl-watchdog.service" <<EOF
[Unit]
Description=Detecta travas do Samsung e aciona o Codex no BoraBrawl

[Service]
Type=oneshot
WorkingDirectory=${repo//%/%%}/app
ExecStart=$(unit_path "$venv/bin/python") -B -m borabrawl_web.watchdog --repo $(unit_path "$repo") --state-dir $(unit_path "$state_dir/circuit-top3")
Environment="PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
Nice=12
CPUWeight=10
IOWeight=10
UMask=0077
TimeoutStartSec=8min
EOF
chmod 644 "$unit_dir/borabrawl-watchdog.service"

cat > "$unit_dir/borabrawl-watchdog.timer" <<'EOF'
[Unit]
Description=Observa o avanço do circuito no Samsung

[Timer]
OnActiveSec=10s
OnUnitInactiveSec=15s
AccuracySec=2s

[Install]
WantedBy=timers.target
EOF
chmod 644 "$unit_dir/borabrawl-watchdog.timer"

systemctl --user daemon-reload
systemctl --user enable --now borabrawl-operations.timer borabrawl-watchdog.timer
"$here/install-telegram.sh"
echo 'BoraBrawl instalado. Use bora-brawl para iniciar e chega-brawl para encerrar.'

# Pyla-RL

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](app/docs/LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Platform](https://img.shields.io/badge/platform-Windows-0078D6?logo=windows&logoColor=white)](https://github.com/CodeBanana69/Pyla-RL)
[![Focus](https://img.shields.io/badge/mode-Showdown%20(trio)-FF9F0A)](README.md#features)
[![Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/xUusk3fw4A)
[![GitHub stars](https://badgen.net/github/stars/CodeBanana69/Pyla-RL?label=stars&icon=github)](https://github.com/CodeBanana69/Pyla-RL/stargazers)

**Showdown-focused Brawl Stars bot for Windows** — LDPlayer and MuMu, **aimbot** (smart lead aim), **dodgebot** (combat strafe dodge), analog joystick movement, farm-plan queue, and remote control from Discord or Telegram.

Pyla-RL is **free and open source**. Do not pay for copies, repacks, or "premium builds."

| | |
|---|---|
| **Source** | https://github.com/CodeBanana69/Pyla-RL |
| **Community** | [Pyla Discord](https://discord.gg/xUusk3fw4A) |
| **Tutorials** | [docs/TUTORIAL.md](app/docs/TUTORIAL.md) |
| **Quick start** | [Get started](#quick-start) below |

> **Note:** This is a source-code fork with a one-click Windows setup helper. Official builds and support are also available through the Pyla Discord. See [docs/ANTI_RESELLING.md](app/docs/ANTI_RESELLING.md).

## Screenshots

| Hub — Overview | Hub — Farm Plan | Pyla-RL Control |
|:---:|:---:|:---:|
| ![Hub Overview](app/docs/assets/hub-overview.png) | ![Farm Plan](app/docs/assets/hub-farm-plan.png?v=20260613) | ![Control window](app/docs/assets/control-window.png) |
| Pre-flight checks, updater button, performance profiles | Queue builder, Push All presets, import/export | Pause window, status pill, IPS graph, session strip |

Enable **Debug Screen** in Hub settings for a live vision overlay (player, walls, fog, ranges) while the bot runs.

## How it works

```mermaid
flowchart LR
  emulator[Android emulator] --> scrcpy[scrcpy feed]
  scrcpy --> vision[Vision ONNX models]
  vision --> play[play.py logic]
  play --> input[window_controller joystick]
```

## Features

### Showdown gameplay

| | |
|---|---|
| Aimbot | Smart lead aim tracks moving enemies and aims the attack joystick ahead of them |
| Dodgebot | Combat dodge strafes sideways while shooting hittable enemies; respects walls and line of sight |
| Analog joystick | Continuous angle movement — smoother than WASD tap modes |
| Teammate follow | Follows trio mates when no enemy is visible; hysteresis avoids ping-pong |
| Team spacing | Orbits when grouped; biases back toward the team |
| Fog escape | Detects poison fog and overrides movement to flee |
| Wall unstuck | Semicircle escape when pressed against walls |
| Trophy tracking | 1st / 2nd / 3rd / 4th place end screens update trophies correctly |

### Hub and automation

| | |
|---|---|
| Farm plan queue | Build, sort, import/export brawler push targets |
| Push All 1k | Auto-queue every brawler under 1000 trophies |
| Brawl Stars API | Trophy autofill when picking brawlers ([setup guide](app/docs/tutorials/brawl-stars-api.md)) |
| Multi-instance | Parallel LDPlayer / MuMu bots ([guide](app/docs/tutorials/multi-instance.md)) |
| Performance profiles | Balanced, low-end, quality, high-ips presets |
| Update pill | Header pill checks `main`-branch freshness; popover shows commits and launches `updater.exe` |
| EN/RU UI | Language toggle in the Hub header; pause window strings follow the same catalog |

### Remote control

| | |
|---|---|
| Discord | `/pause`, `/start`, `/status`, `/screenshot`, `/queue`, `/push`, and more ([guide](app/docs/tutorials/discord-remote-control.md)) |
| Telegram | `/pause`, `/resume`, `/status`, `/screenshot`, farm-plan commands ([guide](app/docs/tutorials/telegram.md)) |
| Pause visibility | F8 pause; polished **Pyla-RL Control** window with status pill, IPS graph, and session strip |

### Reliability

| | |
|---|---|
| Crash recovery | Relaunch Brawl Stars if another app is in foreground |
| Feed recovery | Restart scrcpy on frozen video instead of looping app restarts |
| Idle dialog | Presses Reload on disconnect prompts |
| IPS status line | Live `IPS | feed FPS` in the terminal |

## Quick start

### Ubuntu com Android por USB

No Ubuntu, conecte o telefone autorizado para depuração USB e execute `bash linux/install.sh` na raiz do repositório. A instalação usa Python 3.12, `uv`, o `adb` do Ubuntu e uma unidade systemd de usuário.

- `bora-brawl` silencia o Android, abre o Brawl Stars, apaga a tela física do Samsung e disponibiliza o painel em `http://127.0.0.1:8765`. O painel indica quando o aparelho usa o brilho mínimo para manter a captura.
- No painel, selecione o **Evento da fila** e adicione as metas de cada brawler. Clique em **Iniciar** para começar. **Pausar** e **Parar** liberam o clique e o arrasto pelo vídeo.
- `chega-brawl` encerra o painel, a captura e a automação e fecha o Brawl Stars no telefone. O silêncio total continua ativo no Android.

Cada execução da fila usa o evento escolhido. A meta de saldo soma ganhos e perdas observados. Em Combate Triplo, primeiro lugar conta como vitória. O bot confirma o evento, o mapa e o brawler, abre as recompensas reconhecidas e usa **Jogar de novo** após registrar uma vitória quando a próxima partida puder usar o mesmo brawler e evento.

Se o jogo perder a conexão, o painel indica a reconexão ou a falha de login. A automação reconhece o botão **Tentar novamente**, aumenta o intervalo entre tentativas e aguarda o jogo voltar antes de iniciar outra partida.

A validação local usa o elenco conferido no Samsung. Primeiro avalia três vitórias seguidas de Fute-Brawl com pelo menos um gol do bot em cada jogo. Depois avalia três primeiros lugares seguidos em Combate Triplo, com pelo menos um abate do bot e zero mortes em cada jogo. Abaixo de 10% de bateria, a automação termina a partida em andamento, volta ao lobby e fecha o jogo para carregar. Quando a bateria chega a 80%, a validação retoma com a live desligada.

O histórico em `~/.local/state/borabrawl/logs/gameplay_matches.jsonl` registra o modo, o mapa, o nível, o resultado e as leituras de Super, Acessório e Hipercarga. Os replays de diagnóstico ficam em `gameplay_replays` no mesmo diretório. Em `app/`, use `python -m tools.review_gameplay --history ~/.local/state/borabrawl/logs/gameplay_matches.jsonl --follow` para acompanhar os resultados ou `python -m tools.review_gameplay --replay caminho/match.json` para rever as decisões.

O catálogo de combate foi gerado a partir das tabelas públicas da versão 70.648 e inclui os atributos-base e os perfis alternativos disponíveis nessa fonte. Para atualizar, use `python -m tools.import_brawl_ball_catalog` em `app/` com um diretório contendo `brawlers.json`, `characters`, `skills`, `projectiles_logic` e `area_effects_logic`. As quatro tabelas podem estar em CSV ou no formato JSON do `/v2/raw` da BrawlAPI. O comando recebe `--version` e `--source` e valida o catálogo antes de gravá-lo. [Tabelas públicas](https://github.com/tailsjs/brawl-stars-assets/tree/master/70.648), [BrawlAPI](https://brawlapi.com/)

No Mac, copie `linux/install-mac.sh` pelo SSH que você já usa para acessar o Dell. Com o Tailscale ativo, execute `bash install-mac.sh usuario@dell-no-tailscale`. O instalador cria a chave do painel no Mac e envia somente a chave pública ao Ubuntu. Abra `ssh -NT borabrawl-web` e acesse `http://127.0.0.1:8765` no navegador. O painel funciona com o GNOME desligado.

O painel lê a porcentagem da bateria e o estado de carregamento do Samsung pela USB. A leitura também funciona com a tela bloqueada. O painel mostra quando o telefone precisa de autorização USB ou desbloqueio. Confira os logs do serviço com `journalctl --user -u borabrawl.service -n 40`.

#### Transmitir o jogo ao YouTube

No Mac, abra o [YouTube Studio](https://studio.youtube.com/) no canal que vai transmitir. Em **Criar → Transmitir ao vivo**, selecione **Software de streaming**, confira a visibilidade e ative **Início automático** e **Encerramento automático** na transmissão. Para repetir o fluxo, use a mesma chave e reutilize as configurações. [Configurações de transmissão do YouTube](https://support.google.com/youtube/answer/9854503?hl=pt-BR)

Na sessão SSH de terminal do Ubuntu, execute `bora-brawl live configurar` uma vez e cole a chave de transmissão na entrada oculta. A chave fica em um arquivo privado do usuário.

- `bora-brawl live` conecta o encoder ao YouTube por RTMPS antes de iniciar o painel e abrir o jogo. O encoder oferece 720p e 480p a 30 fps, com áudio interno do Samsung via USB. O alto-falante e o auricular ficam em zero. Durante uma perda temporária da captura ou quando o jogo fica fora do primeiro plano, o encoder envia uma tela de espera silenciosa.
- Abra o painel pelo túnel do Mac e clique em **Iniciar** quando quiser rodar a fila de partidas.
- `chega-brawl` para o encoder, restaura o Silêncio total e fecha o jogo. Com o encerramento automático ativado no YouTube Studio, parar o encoder encerra a live.
- Com a bateria abaixo de 10%, o bot deixa a partida atual terminar, volta ao lobby e encerra o encoder antes de fechar o jogo. O painel continua disponível para acompanhar a bateria. Se a captura se perder por 30 segundos durante o encerramento, o encoder para mesmo sem conseguir confirmar o lobby.

O áudio requer scrcpy com encaminhamento de áudio e Android compatível. O instalador usa um JDK e o Android SDK com Platform e Build Tools para gerar o componente de áudio. A combinação foi validada no Samsung com Android 12 e scrcpy 3.3.4.

O painel mostra a cadência e o bitrate do encoder. O arquivo `~/.local/state/borabrawl/logs/live_health.json` também traz a taxa de quadros novos e os atrasos. O perfil da próxima live pode ser definido em `~/.config/borabrawl/live.env` com `BORABRAWL_LIVE_PROFILE=720p` ou `BORABRAWL_LIVE_PROFILE=480p`. Confira os avisos de recebimento no Studio e os registros com `journalctl --user -u borabrawl-live.service -n 30`.

#### Testes de gameplay sem transmissão

Em `app/`, `python -m tools.simulate_gameplay` testa decisões de ataque, movimento, defesa, Super e objetivos dos dois modos nos perfis do catálogo. Para a rodada real, inicie `python -m borabrawl_web --validation` com o serial USB configurado, o Samsung desbloqueado no lobby e o encoder desligado. O painel usa `~/.local/state/borabrawl/validation` por padrão. Ao iniciar, a automação confere os brawlers da grade com o contador da conta e começa pelo El Primo no Fute-Brawl quando ele estiver no elenco.

O seletor relaciona nomes de skins e mapas em português e inglês com os identificadores da BrawlAPI. O cache em `data/brawler_skins.json` recebe apenas tabelas completas da mesma geração. O catálogo de combate inclui o kit de cada brawler e a estratégia adapta distância, reserva de munição, uso de Super e apoio à equipe. A ocupação de faixas no Fute-Brawl foi comparada aos quadros da final NAVI–FUT, entre 5:45:00 e 5:45:50. [BrawlAPI](https://brawlapi.com/#v2-raw-csv), [final do Mundial de 2026](https://www.youtube.com/watch?v=CEEFBI6bI5w&t=20700s)

Paredes e barris bloqueiam tiros comuns. Arbustos dão cobertura visual e permitem a passagem dos brawlers e dos projéteis. Arremessos por cima de obstáculos e ataques que atravessam paredes usam as regras da habilidade equipada.

A campanha exige três vitórias consecutivas por brawler e por modo. No Showdown Trio só o primeiro lugar conta como vitória. Uma troca de brawler ou de modo interrompe a sequência em curso. Se a bateria ficar abaixo de 10%, o jogo atual pode terminar e o bot aguarda recarga no lobby. O painel mostra o progresso de cada par.

Consulte o histórico com `python -m tools.review_gameplay --history ~/.local/state/borabrawl/validation/logs/gameplay_matches.jsonl --validation`. O relatório identifica as três partidas de cada sequência aprovada, os troféus observados e o consumo de Supers confirmado pelo HUD. Os replays preservam as provas das sequências e as partidas mais recentes de cada brawler em cada modo com e sem vitória. A validação guarda a versão das regras para repetir os pares afetados por um ajuste.

### Windows

1. Run **`setup.exe`** in the project folder (installs Python 3.11 and dependencies).
2. Start **LDPlayer** or **MuMu**, open Brawl Stars, set **1920×1080**.
3. Launch **`pyla-rl.bat`** → Hub **Overview** → pick emulator → **Run Checks**.
4. Build a farm plan on **Farm Plan** (or use the legacy picker) → **START**.
5. Full walkthrough: [docs/tutorials/getting-started.md](app/docs/tutorials/getting-started.md)

<details>
<summary><strong>Emulator troubleshooting</strong></summary>

- Use **`pyla-rl.bat`** only (older launchers are removed by setup).
- **LDPlayer:** enable ADB in Settings → Other settings → ADB debugging, then restart. Default port `5555` (instance 1: `5557`, instance 2: `5559`).
- **MuMu:** confirm ADB is enabled. Default port `16384` (instance 1: `16416`).
- START requires the **ADB device** check. Emulator process, Brawl Stars foreground, and resolution are warnings only.

More: [docs/tutorials/troubleshooting.md](app/docs/tutorials/troubleshooting.md)

</details>

<details>
<summary><strong>Manual developer setup</strong></summary>

- Install Python 3.11 and Git.
- Run `python app/setup.py --pyla-install`.
- Run `python app/main.py` from the install folder (or use `pyla-rl.bat`).

</details>

## Documentation

| Topic | Guide |
|-------|--------|
| All tutorials | [docs/TUTORIAL.md](app/docs/TUTORIAL.md) |
| Repo layout | [docs/REPO_LAYOUT.md](app/docs/REPO_LAYOUT.md) |
| Discord webhooks | [docs/tutorials/discord.md](app/docs/tutorials/discord.md) |
| Discord remote control | [docs/tutorials/discord-remote-control.md](app/docs/tutorials/discord-remote-control.md) |
| Telegram | [docs/tutorials/telegram.md](app/docs/tutorials/telegram.md) |
| Brawl Stars API | [docs/tutorials/brawl-stars-api.md](app/docs/tutorials/brawl-stars-api.md) |
| Circuito Top 3 e treino autônomo | [docs/CIRCUITO_TOP3.md](app/docs/CIRCUITO_TOP3.md) |
| Multi-instance | [docs/tutorials/multi-instance.md](app/docs/tutorials/multi-instance.md) |
| Settings and performance | [docs/tutorials/settings-and-performance.md](app/docs/tutorials/settings-and-performance.md) |
| Anti-reselling | [docs/ANTI_RESELLING.md](app/docs/ANTI_RESELLING.md) |

## Integrations (summary)

**Discord** — Set `webhook_url` for match notifications. For slash commands, add a bot token and enable `discord_control_enabled` in `cfg/discord_config.toml`. Full setup: [discord-remote-control.md](app/docs/tutorials/discord-remote-control.md).

**Telegram** — Create a bot with `@BotFather`, set `bot_token` and `enabled = true` in `cfg/telegram_config.toml`. Full setup: [telegram.md](app/docs/tutorials/telegram.md).

**Brawl Stars API** — Fill `cfg/brawl_stars_api.toml` for trophy autofill and Push All 1k. Full setup: [brawl-stars-api.md](app/docs/tutorials/brawl-stars-api.md). Do not commit filled tokens or passwords.

**Multi-instance** — Enable on the Hub **Instances** tab; each profile gets its own port and farm plan. Full setup: [multi-instance.md](app/docs/tutorials/multi-instance.md).

## Performance and vision

- Run `python app/tools/performance_check.py` if IPS is low.
- Apply a safe profile: `python app/tools/apply_performance_profile.py --profile balanced` (use `--profile low-end` on older laptops).
- Wall model training pipeline: capture → dataset → train → install via `app/tools/capture_wall_samples.py`, `app/tools/train_wall_model.py`, `app/tools/install_vision_model.py`. Details: [settings-and-performance.md](app/docs/tutorials/settings-and-performance.md).

Re-capture README screenshots after major UI changes: `python app/tools/capture_readme_assets.py`

## Tests

```bash
python -m unittest discover -s app/tests -t app
```

Single module from repo root:

```bash
python -m unittest app.tests.test_support_reporter -q
```

CI runs a core subset on every push to `main`.

## Notes

- Localhost fork: online login, auto icon/wall updates, and hosted stats are not enabled by default.
- Vision `.pt` models: https://github.com/AngelFireLA/BrawlStarsBotMaking
- Early-access features are not included before public release.
- **License:** CC BY-NC — do not sell or resell. See [docs/ANTI_RESELLING.md](app/docs/ANTI_RESELLING.md).

## Contributors

- Iyordanov
- AngelFire

## Contribute

Issues and pull requests are welcome. [Pyla Discord](https://discord.gg/xUusk3fw4A) · [Public Trello](https://trello.com/b/SAz9J6AA/public-pyla-trello)

# Circuito Top 3 no Linux

`bora-brawl circuito` inicia o painel e o treino em `http://127.0.0.1:8765`. No Mac, abra o mesmo túnel `ssh -NT borabrawl-web`. `chega-brawl` encerra a sessão. O perfil usa o diretório `circuit-top3` sob `${XDG_STATE_HOME:-$HOME/.local/state}/borabrawl`. O painel informa o progresso comprovado e a situação do simulador. A live requer acionamento explícito.

## Elenco e critérios

| Evento | Ordem de brawlers | Duas partidas seguidas por brawler |
| --- | --- | --- |
| Fute-Brawl | Darryl, Edgar, El Primo | Vitória e gol próprio em cada partida |
| Combate Triplo | Shelly, Edgar, Carl | Primeiro lugar, abate próprio e zero mortes em cada partida |
| Pique-Gema | Ash, 8-Bit, Carl | Vitória, coleta própria de gema e apoio ao time em cada partida |
| Nocaute | Najia, Carl, Darryl | Vitória, zero mortes nas rodadas e pelo menos um abate próprio nas duas partidas |
| Zona Estratégica | Ash, Poco, Jessie | Vitória em cada partida |
| Caça-Estrelas | Najia, 8-Bit, Carl | Vitória, abate próprio e zero mortes em cada partida |
| Roubo | Jessie, 8-Bit, Carl | Vitória em cada partida |

O circuito continua com **Jogar de novo** enquanto o mesmo par estiver pendente. A troca de evento preserva as séries parciais por par. Abaixo de 10%, a fila termina a partida e fecha no lobby para recarregar. Com 80% e uma leitura de bateria válida, o perfil autorizado retoma. O modo USB confirma silêncio do aparelho e display físico apagado ou brilho mínimo. A Supercell descreve as regras de automação em sua [política de jogo limpo](https://supercell.com/en/safe-and-fair-play/). A validação no dispositivo exige um ambiente que permita essa atividade, identificado por `BORABRAWL_CIRCUIT_VENUE` na configuração local `circuit.env`.

## Calibração automática

O serviço executa um processo de simulação por vez, com prioridade baixa e afinidade de um núcleo. A fila principal e a fila experimental dos demais brawlers têm sementes e relatórios separados. Durante partidas, o monitor protege a captura e a latência pausando o simulador quando há pressão persistente. O painel expõe simulações por hora e as amostras de FPS e p95 de gesto coletadas com e sem treino.

O ciclo compara a referência com candidatos de mira, persistência de rota, tiro rápido e recuo. Um ajuste compartilhado passa pelos 21 pares em sementes reservadas. Os escopos menores são evento, evento e perfil de kit, ou evento e brawler. A política fica fixa ao longo de uma série iniciada. O simulador mantém seus candidatos em `data/circuit/versions`, com avaliação por ciclo em `data/circuit/cycles`. As decisões podem ser reprocessadas a partir de um replay, e os resultados de partidas ficam associados à origem e à versão. A referência externa é a separação entre percepção, política e ação usada no [projeto brawlstarsRL](https://github.com/jjeong-11/brawlstarsRL).

A promoção no Samsung exige ensaio controlado com pares comparáveis, no mínimo seis amostras por versão e par afetado, resultado, mortes e p95. Os ensaios são registrados à parte da certificação. A ferramenta arquiva a versão anterior para reversão.

```bash
python -m tools.train_circuit --state-dir "$circuit_state/data/circuit" --cycles 1
python -m tools.review_gameplay --top3 --history "$circuit_state/logs/gameplay_matches.jsonl"
python -m tools.review_gameplay --replay "$replay" --policy "$candidate_policy"
python -m tools.circuit_device --state-dir "$circuit_state" --help
```

## Episódios e publicação

Execute as ferramentas acima a partir de `app`, com o Python instalado pelo BoraBrawl. As trajetórias locais registram observação, ação escolhida, gesto enviado, latência, efeito observado e versão em janelas limitadas. Para gerar um dataset Minari local, instale `linux/requirements-training.txt` em um ambiente de treino. Use `--synthetic` para gerar os 21 exemplos reproduzíveis ou `--episodes` apontando para `data/circuit/episodes`.

```bash
python -m tools.export_circuit_episodes --synthetic \
  --dataset borabrawl/circuit-top3-v0 --directory "$circuit_state/minari"
```

O repositório guarda código, configuração, testes e checkpoints desidentificados. O [checkpoint da validação offline](circuit-training-checkpoint.json) registra as sementes e métricas da amostra inicial. A configuração `circuit_top3_sim_policy.json` inicia novos simuladores com o último ajuste offline publicado. O Samsung usa `circuit_top3_policy.json` e o registro de promoções verificadas em partidas. As capturas USB, a API autenticada e os episódios do aparelho ficam no estado local.

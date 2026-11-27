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

O circuito continua com **Jogar de novo** enquanto o mesmo par estiver pendente e a sala aparecer também no resultado. A troca de evento preserva as séries parciais por par. Abaixo de 10%, a fila termina a partida e fecha no lobby para recarregar. Com 80% e uma leitura de bateria válida, o perfil autorizado retoma. O modo USB confirma silêncio do aparelho e display físico apagado ou brilho mínimo. O serviço recupera a captura e a fila após uma desconexão ou reinício.

## Sala de teste e dados do jogo

A [política de jogo limpo da Supercell](https://supercell.com/en/safe-and-fair-play/) inclui automação de gameplay entre softwares proibidos em seu serviço. Para uma sessão com autorização específica para testes automatizados, configure no `circuit.env` o caminho absoluto `BORABRAWL_CIRCUIT_ROOM` para o manifesto local da sala. `BORABRAWL_CIRCUIT_VENUE` pode fixar o identificador esperado. O manifesto usa a estrutura abaixo, preenchida com os dados do ambiente autorizado.

```json
{
  "venue": "identificador-do-ambiente",
  "package": "org.example.testarena",
  "build": "1.2",
  "lobby": {"text": "Marcador exclusivo da sala de teste", "region": [0.1, 0.05, 0.65, 0.15]},
  "result": {"text": "Marcador exclusivo no resultado", "region": [0.1, 0.05, 0.65, 0.15]}
}
```

As regiões usam coordenadas normalizadas `[x0, y0, x1, y1]` da captura. O campo `result` é opcional. Sem seu marcador o circuito sai do resultado e confirma a sala no lobby antes da próxima partida. Antes de cada lançamento o processo verifica o app em primeiro plano, a versão e o marcador em um quadro USB recente. Durante a espera pelo ambiente, o serviço executa as duas filas de treino e monitora a bateria.

O catálogo público fornece nomes de skins PT/EN e mapas. O cache atualiza de uma geração consistente no lobby. Com a API oficial autenticada, o circuito cruza elenco, rotação e o resultado que corresponde unicamente à tentativa. Gols, coleta, apoio e estatísticas individuais dependem das evidências capturadas. Configurações e credenciais da conta ficam locais.

## Calibração automática

O serviço executa um simulador por vez, com prioridade baixa e afinidade de um núcleo. Cada grupo de quatro ciclos reserva três para o circuito e um para Barley, Bull, Colt, Dynamike, Frank e Jacky. As filas têm sementes e dados separados. Durante partidas, o monitor protege a captura e a latência pausando o simulador quando há pressão persistente. O painel expõe simulações por hora e as amostras de FPS e p95 com e sem treino. Resultados de ensaio USB fora da partida têm identificação própria.

O replay reprocessa decisões gravadas e a arena reativa testa a sequência de efeitos. A arena usa geometria sintética, alcances dos kits, objetivos, arbustos como ocultação e paredes como bloqueio. Aliados e rivais reagem à posse e à pressão. Quatro equipes, gás e cubos entram nos cenários de Trio. Supers, gadgets e hipercarga usam efeitos aproximados do kit. A separação entre percepção, política e ação segue a referência [brawlstarsRL](https://github.com/jjeong-11/brawlstarsRL). As aproximações de rota e controle de espaço no Fute-Brawl também usam hipóteses observadas no [Mundial 2026, entre 5h44m30s e 5h46m](https://www.youtube.com/watch?v=CEEFBI6bI5w&t=20670s).

O ciclo compara candidatos de mira, rota, tiro rápido e recuo. Após três ciclos sem ganho no mesmo par, o Optuna também combina parâmetros. As duas condições de latência usam 64 cenários reservados por par alterado. O relatório discrimina vitórias, partidas válidas, séries, contribuição, mortes, paredes, inversões e p95. Ajustes compartilhados passam pelos 21 pares, e os escopos menores cobrem evento, evento e kit, ou evento e brawler. Falhas recorrentes pedem revisão do par e priorizam cenários de treino. O *self-play* usa uma referência congelada após verificar a diferença entre o modelo e o conjunto reservado de partidas do Samsung.

O treino reavalia um ajuste sobre a política vigente no Samsung e gera uma oferta apenas quando essa combinação passa. O controlador alterna braços de um ensaio no lobby autorizado e exige seis partidas comparáveis por versão e par afetado. Os ensaios ficam fora da certificação. Uma promoção guarda a política anterior e exige melhora mensurável sem regressão. A política fica fixa ao longo da série. Uma promoção de calibração invalida somente a certificação dos pares cujos parâmetros efetivos mudaram. Toda promoção, rejeição e possibilidade de reversão fica registrada em `data/circuit`.

```bash
python -m tools.train_circuit --state-dir "$circuit_state/data/circuit" --cycles 1
python -m tools.review_gameplay --top3 --history "$circuit_state/logs/gameplay_matches.jsonl"
python -m tools.review_gameplay --replay "$replay" --policy "$candidate_policy"
python -m tools.circuit_device --state-dir "$circuit_state" --help
```

## Episódios e publicação

Execute as ferramentas acima a partir de `app`, com o Python instalado pelo BoraBrawl. As trajetórias registram estado, confiança, ação escolhida, gesto enviado, latência e efeito observado. A arena oferece `circuit_arena.make_env` para Gymnasium. Use `--synthetic` para gerar os 21 exemplos reproduzíveis ou `--episodes` apontando para `data/circuit/episodes`.

```bash
python -m tools.export_circuit_episodes --synthetic \
  --dataset borabrawl/circuit-top3-reactive-v2 --directory "$circuit_state/minari"
```

O monitor salva o estado a cada 30 minutos e nas transições de partida, bateria e conclusão. O painel expõe os 21 pares e o serviço gera `data/circuit/certification.json` quando as séries são comprovadas. O treino pausa se o estado detalhado atingir 2 GiB ou o disco livre cair abaixo de 5 GiB. Replays e episódios usam retenção local limitada. O repositório guarda código, configuração, testes e checkpoints desidentificados. O [checkpoint da arena reativa](circuit-reactive-checkpoint.json) registra as sementes reservadas, as regressões encontradas e o ensaio USB. O [checkpoint offline inicial](circuit-training-checkpoint.json) mantém as sementes da simulação anterior.

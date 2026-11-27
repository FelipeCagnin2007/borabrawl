# Painel e treino no Ubuntu

Abra com `bora-brawl`. No Mac, execute `ssh -NT borabrawl-web` e acesse `http://127.0.0.1:8765`. `bora-brawl circuito` abre o Circuito Top 3 com treinamento em paralelo. `chega-brawl` encerra o jogo, o painel, o treino e a live.

## Operação

- **Gameplay** tem os seletores dentro de **Fila personalizada**. Escolha **Modo único** ou **Rodízio**, selecione o modo e adicione um brawler com meta de vitórias seguidas ou saldo de troféus. No modo único, valem as metas do evento selecionado. No rodízio, escolha o modo a cada meta e o bot percorre a fila em blocos de até duas partidas. Durante uma sessão, a próxima fila fica como rascunho no navegador. Use **Parar no lobby** para salvar ou iniciar a nova fila. O Circuito Top 3 tem um botão próprio.
- **Treinamento** mostra ciclos, fila experimental, ensaio no Samsung e versão ativa. O processo é independente do vídeo e do controle USB. O jogo segue com o Samsung mudo e o display físico apagado. A reserva de bateria entra abaixo de 10% e retoma a fila a partir de 80%.
- **Desempenho** consulta resultados e cenas salvas da rodada atual e das rodadas arquivadas. As métricas indicam o tamanho da amostra.
- **Live** usa a chave configurada por `bora-brawl live configurar`. O YouTube Studio permite ativar início e encerramento automáticos no evento. Encerrar a live pelo painel deixa a partida e o treino rodando.

Em **Treinamento → Plano de treino**, escolha **Personalizado**, adicione até cinco brawlers verificados da conta por evento e clique em **Salvar plano**. A arena percorre os pares em rodízio. Salvar durante o treino troca a seleção no próximo ciclo. Se o treino estiver parado, **Iniciar treino** retoma o plano salvo. A conclusão das séries do Samsung e o ciclo do Ubuntu são independentes. Os resultados do plano personalizado ficam na arena e entram na exportação do checkpoint.

**Saúde do bot** mostra a tela observada, tentativas de recuperação, incidentes e estado do backup. O Samsung usa transições confirmadas para ajustar a escolha do brawler e o tempo de espera por telas. Quando uma tela conhecida fica parada, tenta interagir localmente. A reabertura exige duas tentativas locais, 60 segundos sem avanço e confirmação de que a partida terminou. O vídeo da live usa a tela de espera enquanto o jogo volta ao lobby. O circuito preserva as certificações da rodada com a versão de cada prova.

Para receber incidentes no Telegram, crie um bot no [BotFather](https://t.me/BotFather) e, no terminal do Ubuntu, execute `bora-brawl alertas configurar`. Cole o token no prompt oculto e envie o comando exibido no chat privado. Use `bora-brawl alertas testar` para enviar uma mensagem de teste. O pareamento fica na configuração privada do Ubuntu. O painel registra ocorrências mesmo durante falha de entrega.

O painel serve uma cópia local dos ícones retornados pela BrawlAPI. Para atualizar as imagens, execute `python -B -m tools.refresh_panel_icons` em `app` com o Python do BoraBrawl. [Catálogo da BrawlAPI](https://brawlapi.com/icons).

O estado fica em `~/.local/state/borabrawl/circuit-top3` por padrão. Rodadas anteriores ficam no diretório irmão `archives`. O arquivo `data/circuit/round.json` identifica a rodada. O treinador salva políticas e relatórios por versão em `data/circuit`. A promoção no Samsung exige ao menos 20 resultados por versão em condições comparáveis. O ensaio inicial de seis pares pode reprovar uma candidata com regressão acentuada.

## Checkpoints no GitHub

A aba **Treinamento** liga ao [índice dos checkpoints](../training_checkpoints/manifest.json). Cada rodada inclui políticas da arena e do Samsung, versões, ciclos principais e experimentais, propostas e resultados de validação, episódios numéricos e evidência das partidas. Os episódios usam identificadores gerados pelo BoraBrawl. A publicação usa os arquivos selecionados pelo exportador. Vídeos, credenciais e configurações da conta ficam no armazenamento local.

O treino atualiza os dados locais durante a execução. Para gerar uma nova revisão do checkpoint sob demanda, execute no diretório `app` com o Python do ambiente do BoraBrawl.

```sh
python -B -m tools.export_circuit_checkpoint export \
  --state-dir "${XDG_STATE_HOME:-$HOME/.local/state}/borabrawl/circuit-top3" \
  --output training_checkpoints
```

O índice aponta para os arquivos da rodada e registra o SHA-256 de cada pacote. O exportador conserva amostras já publicadas mesmo quando saem da janela de retenção local. Publique a atualização de `app/training_checkpoints` na `main` de `FelipeCagnin2007/borabrawl`.

O timer `borabrawl-operations.timer` publica diariamente a partir das 04:00 UTC, na primeira janela disponível fora da live. Ele cria um checkout separado, usa push fast-forward e só inclui `app/training_checkpoints`. A autorização GitHub disponível no Ubuntu precisa aceitar push na `main`. Confira a data e a situação no painel.

Para recuperar os dados em um diretório vazio, escolha o pacote no índice e use `python -B -m tools.export_circuit_checkpoint restore --bundle CAMINHO_DO_PACOTE --output DIRETÓRIO_VAZIO`. Isso extrai a rodada para inspeção ou para o exportador Minari. A política usada no Samsung continua passando pela validação de campo.

## Verificação de desempenho

No diretório `app`, rode o benchmark com o Python do ambiente do BoraBrawl.

```sh
python -B -m tools.benchmark_circuit --vector
```

No primeiro teste no Ubuntu, os três métodos reproduziram o mesmo resultado nos 168 episódios reservados. A mediana de três repetições foi de 57.833 episódios/h em série, 97.601 com um lote de dois processos e 75.910 com o dispatch vetorizado do Gymnasium.

Com o telefone ocioso, um lote de três processos completou 209.505 episódios/h, ante 141.879 em série, nas mesmas seeds. O perfil do Ubuntu pode usar três processos sem partida em andamento. O modo em partida usa um processo.

O teste de colisão produziu o mesmo resultado em 50 mil segmentos. A rotina anterior levou 293 ms, a rotina Python otimizada levou 144 ms e Numba levou 64 ms após compilação. O treinador usa a rotina Python otimizada. O teste de Numba mediu o núcleo de colisão.

Na amostra em partidas no Samsung, um worker produziu 57,7 FPS de mediana em sete janelas, com 246 ms de gesto p95. O controle coletou 58,8 FPS e 246 ms em 26 janelas. O padrão durante o jogo permanece em um worker, com redução automática sob pressão.

O PettingZoo expõe a arena por `make_parallel_env`. A execução automática com políticas de rivais usa o critério de calibração em sessões reservadas no treinador. O exportador `tools.export_circuit_episodes` gera um conjunto Minari local com os episódios da rodada.

O desvio de dano em área combina contorno, cor, movimento do cenário e persistência. O painel mostra exposição e tempo de saída observados. Mortes próximas a uma área são uma indicação para revisão da cena. O ensaio de políticas novas roda fora da live. O simulador pode continuar em paralelo com prioridade baixa.

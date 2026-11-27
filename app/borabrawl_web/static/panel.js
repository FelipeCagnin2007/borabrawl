const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(node => [node.id, node]));
const phases = {
  stopped: 'Parado', starting: 'Iniciando', running: 'Em execução', pausing: 'Pausando',
  paused: 'Pausado', stopping: 'Encerrando',
};
const trainingPhases = {
  stopped: 'Parado', training: 'Simulando', waiting: 'Entre lotes', paused: 'Pausado',
  throttled: 'Pausa para proteger o Samsung', storage: 'Aguardando espaço', error: 'Falha no treinador',
};
const liveStates = {
  inactive: 'Desligada', active: 'Encoder conectado', activating: 'Conectando',
  deactivating: 'Encerrando', failed: 'Falha no encoder', unavailable: 'Indisponível',
};
const defaultModes = {
  'brawl-ball': 'Fute-Brawl', 'showdown-trio': 'Combate Triplo', 'gem-grab': 'Pique-Gema',
  'knockout': 'Nocaute', 'hot-zone': 'Zona Estratégica', 'bounty': 'Caça-Estrelas', 'heist': 'Roubo',
};
const modeMarks = {
  'brawl-ball': ['⚽︎', 'lavender'], 'showdown-trio': ['✚', 'green'], 'gem-grab': ['◆', 'mauve'],
  'knockout': ['✕', 'red'], 'hot-zone': ['◎', 'peach'], 'bounty': ['★', 'yellow'], 'heist': ['▣', 'blue'],
};
const resultNames = {
  victory: 'Vitória', defeat: 'Derrota', draw: 'Empate',
  '1st': '1º lugar', '2nd': '2º lugar', '3rd': '3º lugar', '4th': '4º lugar',
};
const lobbyNames = {
  brawler: 'Escolher brawler', event: 'Escolher evento', event_transition: 'Abrir ou trocar tela de eventos',
  phone_dialog: 'Resolver diálogo', result_to_lobby: 'Voltar ao lobby', result_to_play: 'Do resultado ao próximo Jogar',
  resource_reward: 'Recompensa',
  reward_unlock: 'Desbloqueio', trophy_reward: 'Recompensa de troféus', daily_star_drop: 'Starr Drop diário',
};
let status = {};
let setup = {};
let draft = {strategy: 'single', mode: 'brawl-ball', queue: []};
let dirty = false;
let busy = false;
let online = false;
let activeTab = 'gameplay';
let videoMode = localStorage.getItem('borabrawl-video') || 'open';
let socket;
let frame;
let pointer;
let drawing = false;
let retryVideo;
let nextSetup = 0;
let setupRevision = 0;
let performanceRequest = 0;
let stopRequested = false;

const tabs = [...document.querySelectorAll('[role=tab]')];
const queueDraftKey = 'borabrawl-queue-draft-v1';
const number = new Intl.NumberFormat('pt-BR');
const datetime = new Intl.DateTimeFormat('pt-BR', {dateStyle: 'short', timeStyle: 'short'});
const value = (n, unit = '') => n == null ? '—' : number.format(n) + unit;
const signed = n => n == null ? '—' : (n > 0 ? '+' : '') + number.format(n);
const short = text => text?.slice(0, 10) || '—';
const modeName = key => (setup.modes || defaultModes)[key] || key || '—';
const brawlerKey = name => name.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]/g, '');
const brawlerName = key => key ? (setup.brawlers || []).find(name => brawlerKey(name) === key) || key : '—';

function node(tag, contents = '', className) {
  const element = document.createElement(tag);
  if (contents) element.textContent = contents;
  if (className) element.className = className;
  return element;
}

function options(select, choices, active = select.value) {
  select.replaceChildren(...choices.map(([key, label]) => new Option(label, key)));
  if (choices.some(([key]) => key === active)) select.value = active;
}

function tableRow(...cells) {
  const row = node('tr');
  for (const cell of cells) {
    const td = node('td');
    if (cell instanceof Node) td.append(cell);
    else td.textContent = cell ?? '—';
    row.append(td);
  }
  return row;
}

function withDetail(title, detail) {
  const wrapper = node('div', title);
  if (detail) wrapper.append(node('small', detail));
  return wrapper;
}

function displayMetrics(container, rows) {
  container.replaceChildren(...rows.map(([label, result]) => {
    const group = node('div');
    group.append(node('dt', label), node('dd', result));
    return group;
  }));
}

function indicator(element, text, state = '') {
  element.textContent = text;
  element.className = state;
}

async function api(path, method = 'GET', body) {
  const response = await fetch(path, {
    method, cache: 'no-store',
    ...(body ? {headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {}),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'O painel não conseguiu concluir a ação.');
  return data;
}

function feedback(message = '', error = false) {
  ui.feedback.hidden = !message;
  indicator(ui.feedback, message, error ? 'feedback bad' : 'feedback good');
}

function setTab(name, focus = false) {
  activeTab = tabs.some(tab => tab.getAttribute('aria-controls') === name) ? name : 'gameplay';
  for (const tab of tabs) {
    const id = tab.getAttribute('aria-controls');
    const active = id === activeTab;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
    ui[id].hidden = !active;
    if (active && focus) tab.focus();
  }
  syncVideo();
  if (activeTab === 'performance') refreshPerformance();
}

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener('click', () => setTab(tab.getAttribute('aria-controls')));
  tab.addEventListener('keydown', event => {
    const position = {
      ArrowLeft: (index + tabs.length - 1) % tabs.length, ArrowRight: (index + 1) % tabs.length,
      Home: 0, End: tabs.length - 1,
    }[event.key];
    if (position === undefined) return;
    event.preventDefault();
    setTab(tabs[position].getAttribute('aria-controls'), true);
  });
}

function canEdit() {
  return online && !busy && status.phase === 'stopped';
}

function canChangeQueue() {
  return !!setup.modes && !busy;
}

function usesMode(row) {
  return draft.strategy === 'rotation' || row.mode === draft.mode;
}

function activeQueue() {
  return draft.queue.filter(usesMode);
}

function planPayload(plan) {
  const {strategy, mode, queue} = plan;
  return {strategy, mode, queue: queue.map(({brawler, mode, goal_kind, push_until}) => ({brawler, mode, goal_kind, push_until}))};
}

function draftFromStorage(data) {
  try {
    const saved = JSON.parse(localStorage.getItem(queueDraftKey));
    if (!saved || !['single', 'rotation'].includes(saved.strategy) || !Object.hasOwn(data.modes, saved.mode)
        || !Array.isArray(saved.queue) || saved.queue.length > 200) return null;
    if (saved.queue.some(row => !row || typeof row.brawler !== 'string' || !Object.hasOwn(data.modes, row.mode)
        || !Object.hasOwn(data.goal_kinds, row.goal_kind) || !Number.isSafeInteger(row.push_until)
        || row.push_until < 1 || row.push_until > 100000)) return null;
    return planPayload(saved);
  } catch {
    return null;
  }
}

function syncDraft() {
  const payload = JSON.stringify(planPayload(draft));
  dirty = !!setup.modes && payload !== JSON.stringify(planPayload(setup));
  try {
    if (dirty) localStorage.setItem(queueDraftKey, payload);
    else localStorage.removeItem(queueDraftKey);
  } catch {
    // The in-page draft also works when browser storage is unavailable.
  }
}

function showModeChoices(modes) {
  ui['mode-choices'].replaceChildren(...Object.entries(modes).map(([key, label]) => {
    const choice = node('label', '', 'mode-choice');
    const input = node('input');
    input.type = 'radio';
    input.name = 'event';
    input.value = key;
    input.checked = key === draft.mode;
    const [symbol, color] = modeMarks[key] || ['◇', 'lavender'];
    choice.dataset.color = color;
    const mark = node('span', symbol, 'mode-mark');
    mark.setAttribute('aria-hidden', 'true');
    choice.append(input, mark, node('span', label, 'mode-name'));
    return choice;
  }));
}

function renderInputs() {
  const editing = canChangeQueue();
  const stopped = canEdit();
  const inSession = online && !!status.phase && status.phase !== 'stopped';
  if (!inSession) stopRequested = false;
  const profile = status.profile === 'circuit' ? 'Circuito Top 3' : 'Fila personalizada';
  ui['session-label'].textContent = !online ? 'Aguardando o painel…' : inSession
    ? profile + (stopRequested ? ' · parando no lobby' : ' · ' + (phases[status.phase] || status.phase).toLowerCase())
    : status.battery_wait ? 'Aguardando recarga do Samsung' : 'Nenhuma fila em execução';
  ui['queue-edit-note'].hidden = !inSession;
  ui['queue-edit-note'].textContent = 'Monte a próxima fila aqui. Para salvar e iniciar, pare a sessão no lobby.';
  ui['save-state'].textContent = !setup.modes ? 'Carregando fila…' : dirty ? 'Rascunho' : 'Fila salva';
  ui['save-state'].classList.toggle('unsaved', dirty);
  for (const control of ui['queue-card'].querySelectorAll('input, select, .add-button, .queue-controls button')) {
    control.disabled = !editing || control.dataset.boundary === 'true';
  }
  ui['save-queue'].disabled = !stopped || !editing || !dirty;
  ui['pause-bot'].hidden = !inSession;
  ui['stop-bot'].hidden = !inSession;
  const pending = activeQueue().some(row => row.unchecked || (row.progress ?? 0) < row.push_until);
  ui['start-queue'].disabled = !stopped || !editing || !pending || status.phone !== 'ready' || !!status.battery_wait;
  ui['start-circuit'].disabled = !stopped || !!status.battery_wait;
  ui['pause-bot'].disabled = !online || busy || stopRequested || !['running', 'paused'].includes(status.phase);
  ui['pause-bot'].textContent = status.phase === 'paused' ? 'Retomar' : 'Pausar';
  ui['stop-bot'].disabled = !online || busy || stopRequested || !['running', 'paused', 'starting'].includes(status.phase);
  ui['stop-bot'].textContent = stopRequested ? 'Parando no lobby…' : status.phase === 'paused' ? 'Encerrar pausa' : 'Parar no lobby';
}

function queueAction(label, symbol, action, boundary = false) {
  const button = node('button', symbol);
  button.type = 'button';
  button.setAttribute('aria-label', label);
  button.title = label;
  button.dataset.boundary = String(boundary);
  button.addEventListener('click', action);
  return button;
}

function changeQueue() {
  syncDraft();
  renderQueue();
}

function moveRow(index, destination) {
  const [row] = draft.queue.splice(index, 1);
  draft.queue.splice(destination, 0, row);
  changeQueue();
}

function renderQueue() {
  const rotation = draft.strategy === 'rotation';
  ui['mode-help'].textContent = rotation ? 'Escolha o modo da próxima meta. O bot alterna a fila em blocos de até duas partidas.'
    : 'Só entram na fila as metas do modo escolhido.';
  ui['goal-mode'].textContent = modeName(draft.mode);
  for (const choice of ui['format-choices'].querySelectorAll('input')) choice.checked = choice.value === draft.strategy;
  for (const choice of ui['mode-choices'].querySelectorAll('input')) choice.checked = choice.value === draft.mode;
  const indexes = draft.queue.map((_, index) => index);
  const active = indexes.filter(index => usesMode(draft.queue[index]));
  const inactive = indexes.filter(index => !usesMode(draft.queue[index]));
  const names = {...setup.goal_kinds, 'win-streak': 'Vitórias seguidas'};
  const rows = group => group.map((index, position) => {
    const item = draft.queue[index];
    const brawlerLabel = brawlerName(item.brawler);
    const modeLabel = modeName(item.mode);
    const goalLabel = brawlerLabel + ' em ' + modeLabel;
    const kind = node('select');
    kind.setAttribute('aria-label', 'Meta de ' + goalLabel);
    options(kind, Object.entries(names).filter(([key]) =>
      ['win-streak', 'trophies-earned', item.goal_kind].includes(key)), item.goal_kind);
    kind.addEventListener('change', () => {
      item.goal_kind = kind.value;
      item.progress = null;
      item.unchecked = 0;
      changeQueue();
    });
    const target = node('input');
    target.type = 'number';
    target.min = '1';
    target.max = '100000';
    target.value = item.push_until;
    target.required = true;
    target.setAttribute('aria-label', 'Quantidade para ' + goalLabel);
    target.addEventListener('change', () => {
      if (!target.reportValidity()) {
        target.value = item.push_until;
        return;
      }
      item.push_until = target.valueAsNumber;
      changeQueue();
    });
    const goal = node('div', '', 'queue-goal-editor');
    goal.append(kind, target);
    const completed = !item.unchecked && item.progress >= item.push_until;
    const note = item.unchecked ? 'Saldo a confirmar' : completed ? 'Meta concluída' : '';
    const progress = node('div', '', 'queue-progress');
    const caption = node('div', '', 'progress-caption');
    caption.append(node('span', names[item.goal_kind] || 'Progresso'), node('strong', value(item.progress) + ' / ' + value(item.push_until)));
    const meter = node('progress');
    meter.max = item.push_until;
    meter.value = Math.max(0, item.progress || 0);
    meter.setAttribute('aria-label', 'Progresso de ' + goalLabel);
    progress.append(caption, meter);
    if (note) progress.append(node('small', note, completed ? 'good' : ''));
    const actions = node('div', '', 'queue-controls');
    actions.append(queueAction('Subir ' + goalLabel, '↑', () => moveRow(index, group[position - 1]), position === 0),
      queueAction('Descer ' + goalLabel, '↓', () => moveRow(index, group[position + 1]), position === group.length - 1),
      queueAction('Remover ' + goalLabel, '×', () => {
        draft.queue.splice(index, 1);
        changeQueue();
      }));
    const row = node('li', '', 'queue-item');
    row.classList.toggle('goal-complete', completed);
    const head = node('div', '', 'queue-item-head');
    const brawler = node('div', '', 'queue-item-name');
    brawler.append(node('strong', brawlerLabel), node('small', modeLabel));
    head.append(brawler, actions);
    row.append(head, goal, progress);
    return row;
  });
  ui['queue-count'].textContent = active.length + (active.length === 1 ? ' meta' : ' metas');
  ui['queue-rows'].hidden = !active.length;
  ui['queue-rows'].replaceChildren(...rows(active));
  ui['queue-empty'].hidden = !!active.length;
  ui['queue-empty'].textContent = rotation ? 'Adicione a primeira combinação de modo e brawler.'
    : 'Adicione um brawler para jogar ' + modeName(draft.mode) + '.';
  ui['other-goals'].hidden = !inactive.length;
  ui['other-count'].textContent = '(' + inactive.length + ')';
  ui['other-rows'].replaceChildren(...rows(inactive));
  renderInputs();
}

function applySetup(data) {
  const current = JSON.stringify(draft);
  const names = JSON.stringify(setup.brawlers);
  const modesChanged = JSON.stringify(setup.modes) !== JSON.stringify(data.modes);
  const newDraft = !setup.modes ? draftFromStorage(data) : dirty ? draft : null;
  setup = data;
  const editingRow = [ui['queue-rows'], ui['other-rows']].some(rows => rows.contains(document.activeElement));
  if (!editingRow) {
    const serverRows = new Map(data.queue.map(row => [row.brawler + '/' + row.mode, row]));
    draft = planPayload(newDraft || data);
    for (const row of draft.queue) {
      const match = serverRows.get(row.brawler + '/' + row.mode);
      row.progress = match?.goal_kind === row.goal_kind ? match.progress : 0;
      row.unchecked = match?.goal_kind === row.goal_kind ? match.unchecked : 0;
    }
    syncDraft();
  }
  if (names !== JSON.stringify(setup.brawlers)) {
    options(ui.brawler, [['', 'Escolher…'], ...(data.brawlers || []).map(name => [brawlerKey(name), name])]);
  }
  if (modesChanged) showModeChoices(data.modes);
  if (modesChanged || current !== JSON.stringify(draft)) renderQueue();
  ui['roster-note'].hidden = !!data.roster_verified;
}

for (const [id, key] of [['format-choices', 'strategy'], ['mode-choices', 'mode']]) {
  ui[id].addEventListener('change', event => {
    draft[key] = event.target.value;
    changeQueue();
  });
}
ui['new-kind'].addEventListener('change', () => {
  const trophies = ui['new-kind'].value === 'trophies-earned';
  ui['target-label'].textContent = trophies ? 'Troféus' : 'Vitórias';
  ui['goal-help'].textContent = trophies ? 'As derrotas podem diminuir o saldo.' : 'Uma derrota zera a sequência.';
});
ui['add-goal'].addEventListener('submit', event => {
  event.preventDefault();
  if (!canChangeQueue() || !ui['add-goal'].reportValidity()) return;
  if (draft.queue.some(row => row.brawler === ui.brawler.value && row.mode === draft.mode)) {
    feedback('Esse brawler já tem uma meta neste modo.', true);
    return;
  }
  draft.queue.push({brawler: ui.brawler.value, mode: draft.mode, goal_kind: ui['new-kind'].value,
    push_until: ui['new-target'].valueAsNumber, progress: 0, unchecked: 0});
  feedback();
  changeQueue();
});

async function act(handler) {
  if (busy) return;
  busy = true;
  feedback();
  renderInputs();
  try {
    await handler();
  } catch (error) {
    feedback(error.message, true);
  } finally {
    busy = false;
    renderStatus();
  }
}

async function saveQueue() {
  setupRevision += 1;
  const data = await api('/api/setup', 'PUT', planPayload(draft));
  dirty = false;
  applySetup(data);
  feedback('Fila salva.');
}

async function bot(action) {
  await act(async () => {
    if (action === 'start' && dirty) await saveQueue();
    status = await api('/api/bot/' + action, 'POST');
    if (action === 'start') feedback('Fila iniciada no Samsung.');
    if (action === 'stop-at-lobby') {
      stopRequested = true;
      feedback('A automação vai encerrar no lobby.');
    }
  });
}

ui['save-queue'].addEventListener('click', () => act(saveQueue));
ui['start-queue'].addEventListener('click', () => bot('start'));
ui['start-circuit'].addEventListener('click', () => bot('start-circuit'));
ui['pause-bot'].addEventListener('click', () => bot(status.phase === 'paused' ? 'resume' : 'pause'));
ui['stop-bot'].addEventListener('click', () => bot(status.phase === 'paused' ? 'stop' : 'stop-at-lobby'));
ui['open-game'].addEventListener('click', () => act(() => api('/api/game/open', 'POST')));
for (const action of ['start', 'stop']) {
  ui[action + '-live'].addEventListener('click', () => act(async () => {
    status.live = await api('/api/live/' + action, 'POST');
  }));
}
for (const action of ['start', 'pause', 'stop']) {
  ui[action + '-training'].addEventListener('click', () => act(async () => {
    const requested = action === 'pause' && status.circuit?.training?.phase === 'paused' ? 'resume' : action;
    const training = await api('/api/training/' + requested, 'POST');
    status.circuit = {...status.circuit, training};
  }));
}
ui['rollback-training'].addEventListener('click', () => act(async () => {
  const training = await api('/api/training/rollback/' + ui['policy-versions'].value, 'POST');
  status.circuit = {...status.circuit, training};
  feedback('Versão restaurada.');
}));

function renderTraining() {
  const training = status.circuit?.training || {};
  const validation = status.gameplay?.validation || {};
  const running = ['training', 'waiting', 'throttled', 'storage', 'paused'].includes(training.phase);
  ui['start-training'].disabled = !online || busy || running;
  ui['pause-training'].disabled = !online || busy || !running;
  ui['pause-training'].textContent = training.phase === 'paused' ? 'Retomar treino' : 'Pausar treino';
  ui['stop-training'].disabled = !online || busy || !running;
  displayMetrics(ui['training-metrics'], [
    ['Estado', trainingPhases[training.phase] || 'Aguardando'], ['Ciclo', value(training.cycle)],
    ['Simulações/h', value(training.simulations_per_hour)], ['Processos', value(training.workers || 0)],
    ['Versão no Samsung', short(training.device_policy)], ['Rodada', training.round?.id?.split('T')[0] || '—'],
  ]);
  const focus = training.focus;
  ui['training-note'].textContent = focus ? 'Treinando ' + brawlerName(focus.brawler) + ' · ' + modeName(focus.mode)
    + (training.optimizer ? ' · ' + training.optimizer : '')
    + (training.replay_observations?.episodes ? ' · ' + value(training.replay_observations.episodes)
      + ' episódios reais analisados' : '') : 'Aguardando o primeiro lote.';
  if (training.phase === 'throttled') ui['training-note'].textContent = 'Simulação em pausa por pressão de captura, latência ou USB.';
  if (training.phase === 'storage') ui['training-note'].textContent = 'Simulação em pausa pelo limite de armazenamento.';
  ui['training-extra'].hidden = !training.extras?.focus;
  if (!ui['training-extra'].hidden) ui['training-extra'].textContent =
    'Fila experimental · ' + brawlerName(training.extras.focus.brawler) + ' · ' + modeName(training.extras.focus.mode);
  ui['versions-wrap'].hidden = !training.device_versions?.length;
  if (!ui['versions-wrap'].hidden) options(ui['policy-versions'],
    training.device_versions.map(version => [version, short(version)]));
  ui['rollback-training'].disabled = !canEdit();
  ui['circuit-count'].textContent = validation.total ? validation.done + ' / ' + validation.total + ' certificados' : '—';
  ui['circuit-rows'].replaceChildren(...(validation.pairs || []).map(item => tableRow(
    withDetail(item.name || brawlerName(item.brawler), item.event || modeName(item.mode)),
    value(item.current) + ' / ' + value(validation.goal), value(item.matches),
    item.failure || (item.unavailable ? 'Evento fora da rotação' : '—'),
  )));
  ui['simulation-rows'].replaceChildren(...(training.results || []).map(item =>
    tableRow(withDetail(brawlerName(item.brawler), modeName(item.mode)), value(item.wins), value(item.trials))));
  const offer = training.offer_detail;
  const field = status.gameplay?.field_check || training.last_field_check;
  const trial = validation.controlled_trial;
  const messages = [];
  if (offer) {
    messages.push('Candidata ' + short(offer.version) + ' · ' + modeName(offer.focus?.mode));
    messages.push(value(offer.wins_before) + ' → ' + value(offer.wins_after)
      + ' vitórias na arena · ' + value(offer.samples) + ' por versão');
  }
  if (trial) messages.push('Ensaio no Samsung · ' + trial.attempts + ' / ' + trial.target + ' na etapa atual');
  if (field) messages.push(field.passed ? 'Versão aprovada no Samsung.' : 'Último ensaio aguardou evidência ou apontou regressão.');
  ui['field-details'].replaceChildren(...(messages.length ? messages : ['Aguardando uma candidata elegível.']).map(text => node('p', text)));
  const impact = training.device_impact || {};
  displayMetrics(ui['impact-metrics'], [
    ['FPS com treino', value(impact.with_training?.fps)], ['FPS sem treino', value(impact.without_training?.fps)],
    ['Gesto p95 com treino', value(impact.with_training?.gesture_p95, ' ms')],
    ['Gesto p95 sem treino', value(impact.without_training?.gesture_p95, ' ms')],
  ]);
  ui['impact-note'].textContent = 'Amostras com treino ' + value(impact.with_training?.samples || 0)
    + ' · sem treino ' + value(impact.without_training?.samples || 0);
}

function renderStatus() {
  const ready = online && status.phone === 'ready';
  const game = status.gameplay || {};
  const live = status.live || {};
  const liveState = live.state || 'inactive';
  const battery = status.battery?.percent;
  indicator(ui['usb-status'], ready ? 'USB conectado' : online ? 'Aguardando' : 'Sem conexão', ready ? 'good' : 'warn');
  indicator(ui['battery-status'], value(battery, '%'), battery < 10 ? 'bad' : status.battery_wait ? 'warn' : '');
  indicator(ui['bot-status'], online ? phases[status.phase] || 'Parado' : '—',
    online && status.phase === 'running' ? 'good' : online && status.phase === 'paused' ? 'warn' : '');
  indicator(ui['live-status'], online ? liveStates[liveState] || liveState : '—',
    liveState === 'active' ? 'good' : liveState === 'failed' ? 'bad' : '');
  ui['device-note'].textContent = ready ? [
    status.silenced ? 'Aparelho mudo' : '', status.display === 'off' ? 'Tela física apagada' : '',
    status.capture_fps ? value(Math.round(status.capture_fps), ' FPS') : '',
  ].filter(Boolean).join(' · ') : status.detail || 'Aguardando o Samsung.';
  ui['video-viewport'].classList.toggle('accepts-touch', online && !!status.control);
  ui['open-game'].hidden = !online || status.phone !== 'standby' || (status.battery_wait && !status.battery_wait.ready);
  const title = game.brawler ? brawlerName(game.brawler) + ' · ' + modeName(game.mode) : '';
  const note = status.error || (status.battery_wait
    ? 'Aguardando o Samsung carregar até ' + status.battery_wait.target + '%.'
    : [game.notice,
      game.last_result ? 'Último resultado · ' + (resultNames[game.last_result] || game.last_result) : ''].filter(Boolean).join(' · '));
  if (ui['match-title'].textContent !== title) ui['match-title'].textContent = title;
  if (ui['match-note'].textContent !== note) ui['match-note'].textContent = note;
  ui['match-status'].hidden = !title && !note;
  ui['live-note'].textContent = live.profile ? [
    live.profile, value(live.fps, ' FPS'), value(live.encoded_mbps, ' Mb/s'), 'Confira a publicação no Studio.',
  ].join(' · ') : liveStates[liveState] || liveState;
  ui['live-note'].hidden = !live.profile && liveState === 'inactive';
  const liveStarted = ['active', 'activating', 'deactivating'].includes(liveState);
  ui['start-live'].hidden = liveStarted;
  ui['stop-live'].hidden = !liveStarted;
  ui['start-live'].disabled = !ready || busy || !!status.battery_wait || !['inactive', 'failed'].includes(liveState);
  ui['stop-live'].disabled = !online || busy || !['active', 'activating'].includes(liveState);
  renderInputs();
  if (activeTab === 'training') renderTraining();
}

async function watch() {
  try {
    status = await api('/api/status');
    online = true;
    const now = Date.now();
    if (now >= nextSetup && !busy) {
      nextSetup = now + 6000;
      const revision = setupRevision;
      const data = await api('/api/setup');
      if (!busy && revision === setupRevision) applySetup(data);
      if (activeTab === 'performance') await refreshPerformance();
    }
  } catch {
    online = false;
  } finally {
    renderStatus();
    setTimeout(watch, 1700);
  }
}

async function refreshPerformance() {
  const request = ++performanceRequest;
  const form = ui['performance-filters'];
  const query = new URLSearchParams(new FormData(form));
  try {
    const data = await api('/api/performance?' + query);
    if (request !== performanceRequest || activeTab !== 'performance') return;
    options(form.elements.round, data.rounds.map(name => [name, name === 'current' ? 'Atual' : name.replace('circuit-top3-', '')]));
    for (const [key, filter] of Object.entries(data.filters)) {
      const label = key === 'mode' ? modeName : key === 'brawler' ? brawlerName : key === 'version' ? short : value => value;
      options(form.elements[key], [['', 'Todos'], ...filter.map(item => [item, label(item)])]);
    }
    const summary = data.summary;
    displayMetrics(ui['performance-metrics'], [
      ['Partidas confirmadas', summary.confirmed + ' / ' + summary.matches],
      ['Taxa de vitória', summary.confirmed ? value(Math.round(100 * summary.wins / summary.confirmed), '%') : '—'],
      ['Vitórias válidas', value(summary.qualified)], ['Melhor sequência', value(summary.best_streak)],
      ['Saldo de troféus', summary.trophy_matches ? signed(summary.trophy_delta) : '—'],
      ['Gols / gemas', value(summary.goals) + ' / ' + value(summary.gems)],
      ['Abates / mortes', summary.stat_matches ? value(summary.kills) + ' / ' + value(summary.deaths) : '—'],
      ['Super / acessório / hiper', [summary.supers, summary.gadgets, summary.hypercharges].map(count => value(count)).join(' / ')],
      ['Gesto p95', value(summary.reaction_ms, ' ms')],
    ]);
    ui['performance-empty'].hidden = !!data.recent.length;
    ui['results-table'].hidden = !data.recent.length;
    const expanded = new Set([...ui['performance-rows'].querySelectorAll('details[open]')].map(item => item.dataset.match));
    ui['performance-rows'].replaceChildren(...data.recent.map(item => {
      const replay = node('details');
      if (item.scenes.length) {
        replay.dataset.match = item.id;
        replay.open = expanded.has(item.id);
        replay.append(node('summary', 'Ver cenas'));
        for (const scene of item.scenes) {
          const link = node('a', scene.label);
          link.href = scene.url;
          link.target = '_blank';
          link.rel = 'noopener';
          replay.append(link);
        }
      }
      const match = withDetail(brawlerName(item.brawler),
        [modeName(item.mode), item.map, datetime.format(new Date(item.at * 1000))].filter(Boolean).join(' · '));
      return tableRow(match, item.confirmed ? resultNames[item.result] || item.result : 'Inconclusivo',
        signed(item.trophy_delta), item.scenes.length ? replay : '—');
    }));
    ui['lobby-empty'].hidden = !!data.lobby.length;
    ui['lobby-table'].hidden = !data.lobby.length;
    ui['lobby-rows'].replaceChildren(...data.lobby.map(item => tableRow(lobbyNames[item.action] || item.action,
      item.confirmed + ' / ' + item.samples, value(item.seconds_p95, ' s'))));
  } catch (error) {
    if (request === performanceRequest && activeTab === 'performance') feedback(error.message, true);
  }
}
ui['performance-filters'].addEventListener('submit', event => {
  event.preventDefault();
  feedback();
  refreshPerformance();
});
ui['performance-filters'].elements.round.addEventListener('change', () => {
  for (const key of ['mode', 'brawler', 'map', 'version']) ui['performance-filters'].elements[key].value = '';
  refreshPerformance();
});

function setVideo(mode) {
  videoMode = mode;
  localStorage.setItem('borabrawl-video', mode);
  syncVideo();
}

function stopVideo() {
  clearTimeout(retryVideo);
  endPointer();
  const previous = socket;
  socket = undefined;
  previous?.close();
  if (frame) {
    const canvas = ui['video-canvas'];
    canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
  }
  frame = undefined;
  ui['video-message'].hidden = false;
}

function syncVideo() {
  const viewport = ui['video-viewport'];
  ui['gameplay-grid'].dataset.video = videoMode;
  viewport.hidden = videoMode === 'closed';
  viewport.classList.toggle('preview', videoMode === 'preview');
  ui['show-video'].hidden = videoMode === 'open';
  ui['show-video'].textContent = videoMode === 'preview' ? 'Expandir vídeo' : 'Mostrar vídeo';
  ui['minimize-video'].hidden = videoMode !== 'open';
  ui['close-video'].hidden = videoMode === 'closed';
  const wanted = activeTab === 'gameplay' && videoMode !== 'closed' && !document.hidden ? videoMode : undefined;
  if (socket && socket.view === wanted) return;
  stopVideo();
  if (wanted) connectVideo(wanted);
}

async function paint(buffer, connection) {
  if (drawing || buffer.byteLength <= 8) return;
  drawing = true;
  try {
    const header = new DataView(buffer);
    const geometry = header.getUint32(0);
    const width = header.getUint16(4);
    const height = header.getUint16(6);
    const bitmap = await createImageBitmap(new Blob([buffer.slice(8)], {type: 'image/jpeg'}));
    try {
      if (socket !== connection) return;
      const canvas = ui['video-canvas'];
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
        ui['video-viewport'].style.setProperty('--video-aspect', width + ' / ' + height);
      }
      canvas.getContext('2d').drawImage(bitmap, 0, 0);
      if (pointer && pointer.geometry !== geometry) endPointer();
      frame = {geometry, width, height};
      ui['video-message'].hidden = true;
    } finally {
      bitmap.close();
    }
  } finally {
    drawing = false;
  }
}

function connectVideo(wanted) {
  const protocol = location.protocol === 'https:' ? 'wss://' : 'ws://';
  const connection = new WebSocket(protocol + location.host + '/ws' + (wanted === 'preview' ? '?view=preview' : ''));
  connection.view = wanted;
  connection.binaryType = 'arraybuffer';
  socket = connection;
  connection.addEventListener('message', event => {
    if (event.data instanceof ArrayBuffer && socket === connection) paint(event.data, connection).catch(() => {});
  });
  connection.addEventListener('close', () => {
    if (socket !== connection) return;
    stopVideo();
    retryVideo = setTimeout(syncVideo, 1600);
  });
}

function point(event, clamp) {
  const {geometry, width, height} = frame;
  const rect = ui['video-viewport'].getBoundingClientRect();
  const scale = Math.min(rect.width / width, rect.height / height);
  const x = (event.clientX - rect.left - (rect.width - width * scale) / 2) / (width * scale);
  const y = (event.clientY - rect.top - (rect.height - height * scale) / 2) / (height * scale);
  if (!clamp && (x < 0 || x > 1 || y < 0 || y > 1)) return undefined;
  return {geometry, x: Math.min(1, Math.max(0, x)), y: Math.min(1, Math.max(0, y))};
}

function touch(action, position) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({action, ...position}));
}

function endPointer(event) {
  if (!pointer || (event && event.pointerId !== pointer.id)) return;
  const {position, id} = pointer;
  pointer = undefined;
  touch('up', position);
  if (ui['video-viewport'].hasPointerCapture(id)) ui['video-viewport'].releasePointerCapture(id);
}

ui['video-viewport'].addEventListener('pointerdown', event => {
  if (videoMode !== 'open' || !frame || !online || !status.control || pointer || event.button !== 0) return;
  const position = point(event, false);
  if (!position) return;
  event.preventDefault();
  pointer = {id: event.pointerId, geometry: position.geometry, position};
  ui['video-viewport'].setPointerCapture(event.pointerId);
  touch('down', position);
});
ui['video-viewport'].addEventListener('pointermove', event => {
  if (!pointer || pointer.id !== event.pointerId || !frame) return;
  const current = pointer;
  current.position = point(event, true);
  if (current.pending) return;
  current.pending = true;
  requestAnimationFrame(() => {
    current.pending = false;
    if (pointer === current) touch('move', current.position);
  });
});
for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  ui['video-viewport'].addEventListener(type, endPointer);
}
window.addEventListener('blur', () => endPointer());
document.addEventListener('visibilitychange', syncVideo);
ui['show-video'].addEventListener('click', () => {
  setVideo('open');
  ui['close-video'].focus();
});
ui['minimize-video'].addEventListener('click', () => {
  setVideo('preview');
  ui['show-video'].focus();
});
ui['close-video'].addEventListener('click', () => {
  setVideo('closed');
  ui['show-video'].focus();
});

if (!['closed', 'preview', 'open'].includes(videoMode)) videoMode = 'open';
showModeChoices(defaultModes);
renderQueue();
setTab('gameplay');
watch();

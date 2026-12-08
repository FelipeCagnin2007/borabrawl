const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(node => [node.id, node]));
const phases = {
  stopped: 'Parado', starting: 'Iniciando', running: 'Em execução', pausing: 'Pausando',
  paused: 'Pausado', stopping: 'Encerrando',
};
const trainingPhases = {
  stopped: 'Parado', training: 'Simulando', waiting: 'Entre lotes', paused: 'Pausado',
  'paused-live': 'Pausado pela live',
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
  resource_reward: 'Recompensa', claw_reward: 'Máquina de garra',
  reward_unlock: 'Desbloqueio', phone_skin_reward: 'Recompensa de visual', phone_reward_confirm: 'Confirmar recompensa alternativa',
  trophy_reward: 'Recompensa de troféus', daily_star_drop: 'Starr Drop diário',
  brawler_route: 'Escolha por busca ou grade', grid_settled: 'Abertura e rolagem da grade',
  star_drop: 'Starr Drop', nova_star_drop: 'Starr Nova', phone_login_error: 'Falha de login',
  phone_inactive: 'Desconexão por inatividade',
  phone_session_conflict: 'Outro dispositivo conectado',
  phone_connecting: 'Reconectando ao jogo', brawler_selection: 'Seleção de brawler', event_selection: 'Seleção de evento',
};
let status = {};
let setup = {};
let draft = {strategy: 'single', mode: 'brawl-ball', queue: []};
let trainingDraft = {kind: 'top3', events: []};
let trainingDirty = false;
let dirty = false;
let busy = false;
let online = false;
let activeTab = 'gameplay';
let decisionSocket;
let decisionTimer;
let decisionVisible = true;
let videoMode = localStorage.getItem('borabrawl-video') || 'open';
let socket;
let frame;
let pointer;
let drawing = false;
let retryVideo;
let nextSetup = 0;
let nextPerformance = 0;
let setupPayload = "";
let lastHealth = "";
let setupRevision = 0;
let performanceRequest = 0;
let stopRequested = false;
let iconCatalog;

const tabs = [...document.querySelectorAll('[role=tab]')];
const queueDraftKey = 'borabrawl-queue-draft-v1';
const maxTrainingBrawlers = 5;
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

function applyGameIcon(element) {
  const group = iconCatalog?.[element.dataset.iconGroup];
  const key = element.dataset.iconKey;
  const cell = group && Object.hasOwn(group, key) ? group[key] : null;
  if (!Array.isArray(cell) || cell.length !== 2) return;
  const [column, row] = cell;
  const x = 100 * column / Math.max(1, iconCatalog.columns - 1);
  const y = 100 * row / Math.max(1, iconCatalog.rows - 1);
  element.style.setProperty('--game-icon-position', x + '% ' + y + '%');
  element.classList.add('has-art');
}

function gameIcon(group, key, small = false) {
  const symbol = group === 'modes' ? modeMarks[key]?.[0] || '◇' : key ? brawlerName(key).slice(0, 1).toUpperCase() : '○';
  const element = node('span', symbol, small ? 'game-icon small-icon' : 'game-icon');
  element.setAttribute('aria-hidden', 'true');
  element.dataset.iconGroup = group;
  element.dataset.iconKey = key || '';
  applyGameIcon(element);
  return element;
}

async function loadGameIcons() {
  try {
    const catalog = await api('/static/game-icons/catalog.json');
    if (!/^[a-f0-9]{16}\.webp$/.test(catalog.sheet) || !Number.isInteger(catalog.columns) || catalog.columns < 1
        || !Number.isInteger(catalog.rows) || catalog.rows < 1) return;
    const image = new Image();
    image.src = '/static/game-icons/' + catalog.sheet;
    await image.decode();
    iconCatalog = catalog;
    document.documentElement.style.setProperty('--game-icon-sheet', `url("${image.src}")`);
    document.documentElement.style.setProperty('--game-icon-scale', `${catalog.columns * 100}% ${catalog.rows * 100}%`);
    for (const element of document.querySelectorAll('.game-icon')) applyGameIcon(element);
  } catch {
    // Keep the text labels and symbols usable if the icon catalog is unavailable.
  }
}

function eventLabel(mode, name = modeName(mode)) {
  const label = node('span', '', 'event-label');
  label.append(gameIcon('modes', mode, true), document.createTextNode(name));
  return label;
}

function characterLabel(key, mode, name = brawlerName(key), event = modeName(mode), detail = '') {
  const label = node('div', '', 'character-label');
  const copy = node('div');
  copy.append(node('strong', name));
  if (mode) {
    const note = node('small');
    note.append(eventLabel(mode, event));
    if (detail) note.append(node('span', detail));
    copy.append(note);
  }
  label.append(gameIcon('brawlers', key), copy);
  return label;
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

function displayMetrics(container, rows) {
  container.replaceChildren(...rows.map(([label, result]) => {
    const group = node('div');
    group.append(node('dt', label), node('dd', result));
    return group;
  }));
}

function indicator(element, text, state = '') {
  if (element.textContent !== text) element.textContent = text;
  if (element.className !== state) element.className = state;
}

let shorts;
let trophies;
const loadShorts = () => shorts ||= import('./shorts.js?v=3')
  .then(module => module.shortsPanel(ui, api, node, displayMetrics, indicator))
  .catch(error => { shorts = undefined; throw error; });
const loadTrophies = () => trophies ||= import('./trophies.js?v=studio-1')
  .then(module => module.trophyPanel(ui, api, node, gameIcon, value, signed))
  .catch(error => { trophies = undefined; throw error; });
const moduleError = error => feedback(error.message, true);

async function api(path, method = 'GET', body) {
  const response = await fetch(path, {
    method,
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
    if (active && focus) tab.focus({preventScroll: true});
    if (active && tab.parentElement.scrollWidth > tab.parentElement.clientWidth) {
      const rail = tab.parentElement;
      rail.scrollLeft = tab.offsetLeft - rail.offsetLeft - 8;
    }
  }
  syncVideo();
  if (activeTab === 'performance') refreshPerformance();
  if (activeTab === 'training') renderTraining();
  if (activeTab === 'shorts') loadShorts().then(panel => panel.refresh(true)).catch(moduleError);
  if (activeTab === 'trophies') loadTrophies().then(panel => { panel.draw(); panel.refresh(); }).catch(moduleError);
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
    choice.dataset.color = modeMarks[key]?.[1] || 'lavender';
    choice.append(input, gameIcon('modes', key), node('span', label, 'mode-name'));
    return choice;
  }));
}

function renderInputs() {
  const editing = canChangeQueue();
  const stopped = canEdit();
  const inSession = online && !!status.phase && status.phase !== 'stopped';
  if (!inSession) stopRequested = false;
  const profile = ({circuit: 'Circuito Top 3', prestige: 'Prestígio 1', collab: 'Collab'})[status.profile] || 'Fila personalizada';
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
  ui['start-prestige'].disabled = !stopped || status.phone !== 'ready' || !!status.battery_wait;
  const prestige = status.gameplay?.prestige;
  const progress = [`${prestige?.done} de ${prestige?.total} brawlers`];
  if (prestige?.brawler) {
    progress.push(brawlerName(prestige.brawler));
    if (prestige.trophies != null) {
      progress.push(prestige.trophies >= prestige.target ? 'Aguardando vitória de promoção' : `${prestige.trophies} / 1.000 troféus`);
    }
  }
  if (prestige?.mode_decision) {
    const decision = prestige.mode_decision;
    const reason = {test: 'Teste curto', keep: 'Evento mantido', fallback: 'Melhor alternativa disponível',
      return: 'Melhor retorno estimado'}[decision.reason];
    progress.push(`${modeName(decision.mode)}: ${reason}`);
    if (decision.rate != null) progress.push(`${value(decision.rate)} troféus/h projetados`);
    if (decision.observed_balance != null) progress.push(`${signed(decision.observed_balance)} confirmados`);
    progress.push(`${decision.verified}/${decision.matches} saldos lidos`);
    const api = {ready: 'API ativa', partial: 'API parcial', pending: 'API a verificar',
      unavailable: 'API indisponível', unconfigured: 'dados do Samsung'}[decision.api];
    if (api) progress.push(api);
  }
  ui['prestige-progress'].textContent = prestige?.total ? progress.join(' · ')
    : 'Avança pelo elenco pelo melhor saldo estimado de troféus por hora.';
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
  ui['goal-mode'].replaceChildren(eventLabel(draft.mode));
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
    head.append(characterLabel(item.brawler, item.mode, brawlerLabel), actions);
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
    updateBrawlerPreview();
  }
  if (modesChanged) showModeChoices(data.modes);
  if (modesChanged || current !== JSON.stringify(draft)) renderQueue();
  ui['roster-note'].hidden = !!data.roster_verified;
}

function updateBrawlerPreview() {
  ui['brawler-preview'].replaceChildren(gameIcon('brawlers', ui.brawler.value));
}

ui.brawler.addEventListener('change', updateBrawlerPreview);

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
  if (activeTab === 'training') renderTraining();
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
ui['start-prestige'].addEventListener('click', () => bot('start-prestige'));
ui['pause-bot'].addEventListener('click', () => bot(status.phase === 'paused' ? 'resume' : 'pause'));
ui['stop-bot'].addEventListener('click', () => bot(status.phase === 'paused' ? 'stop' : 'stop-at-lobby'));
ui['open-game'].addEventListener('click', () => act(() => api('/api/game/open', 'POST')));
ui['open-shorts'].addEventListener('click', () => setTab('shorts', true));
for (const action of ['start', 'stop']) {
  ui[action + '-live'].addEventListener('click', () => act(async () => {
    status.live = await api('/api/live/' + action, 'POST');
  }));
}
for (const action of ['start', 'pause', 'stop']) {
  ui[action + '-training'].addEventListener('click', () => act(async () => {
    const trainingState = status.circuit?.training;
    const requested = action === 'pause' && (trainingState?.phase === 'paused' || trainingState?.manually_paused) ? 'resume' : action;
    const training = await api('/api/training/' + requested, 'POST');
    status.circuit = {...status.circuit, training};
  }));
}
ui['rollback-training'].addEventListener('click', () => act(async () => {
  const training = await api('/api/training/rollback/' + ui['policy-versions'].value, 'POST');
  status.circuit = {...status.circuit, training};
  feedback('Versão restaurada.');
}));

function trainingPlanKey(plan) {
  return JSON.stringify([plan.kind, plan.events.map(event => [event.mode, event.brawlers])]);
}

function changeTrainingPlan() {
  trainingDirty = trainingPlanKey(trainingDraft) !== trainingPlanKey(status.circuit.training.plan);
  renderTraining();
}

ui['training-kind'].addEventListener('change', event => {
  trainingDraft.kind = event.target.value;
  changeTrainingPlan();
});
ui['training-event'].addEventListener('change', renderTraining);
ui['training-brawler'].addEventListener('change', renderTraining);
ui['training-add'].addEventListener('click', () => {
  const mode = ui['training-event'].value;
  const name = ui['training-brawler'].value;
  let event = trainingDraft.events.find(row => row.mode === mode);
  if (event?.brawlers.includes(name) || event?.brawlers.length >= maxTrainingBrawlers) return;
  if (!event) {
    event = {mode, brawlers: []};
    trainingDraft.events.push(event);
  }
  event.brawlers.push(name);
  ui['training-brawler'].value = '';
  changeTrainingPlan();
});
ui['training-pairs'].addEventListener('click', click => {
  const button = click.target.closest('[data-training-name]');
  if (!button) return;
  const event = trainingDraft.events.find(row => row.mode === button.dataset.trainingMode);
  event.brawlers = event.brawlers.filter(name => name !== button.dataset.trainingName);
  trainingDraft.events = trainingDraft.events.filter(row => row.brawlers.length);
  changeTrainingPlan();
  ui['training-brawler'].focus();
});
ui['training-plan'].addEventListener('submit', event => {
  event.preventDefault();
  if (ui['save-training-plan'].disabled) return;
  act(async () => {
    const training = await api('/api/training/plan', 'PUT', trainingDraft);
    status.circuit = {...status.circuit, training};
    trainingDirty = false;
    feedback('Plano de treino salvo.');
  });
});

function updateTrainingOptions(select, choices) {
  const key = JSON.stringify(choices);
  if (select.dataset.choices === key) return;
  options(select, choices);
  select.dataset.choices = key;
}

function renderTrainingPlan(training, running) {
  const saved = training.plan;
  ui['training-plan-section'].hidden = !saved;
  if (!saved) return;
  if (!trainingDirty) trainingDraft = structuredClone(saved);
  const locked = !online || busy;
  const custom = trainingDraft.kind === 'custom';
  for (const radio of ui['training-kind'].querySelectorAll('input')) {
    radio.disabled = locked;
    radio.checked = trainingDraft.kind === radio.value;
  }
  ui['training-builder'].hidden = !custom;
  const eventSelect = ui['training-event'];
  const brawlerSelect = ui['training-brawler'];
  updateTrainingOptions(eventSelect, Object.entries(setup.modes || defaultModes));
  const event = trainingDraft.events.find(row => row.mode === eventSelect.value);
  const names = Object.entries(setup.training_brawlers || {});
  const atLimit = (event?.brawlers.length || 0) >= maxTrainingBrawlers;
  const choices = names.filter(([key]) => !event?.brawlers.includes(key)).sort(([, a], [, b]) => a.localeCompare(b, 'pt-BR'));
  const placeholder = atLimit ? 'Limite atingido' : choices.length ? 'Escolher…' : 'Sem opções';
  updateTrainingOptions(brawlerSelect, [['', placeholder], ...(atLimit ? [] : choices)]);
  eventSelect.disabled = locked;
  brawlerSelect.disabled = locked || atLimit || !choices.length;
  ui['training-add'].disabled = brawlerSelect.disabled || !brawlerSelect.value;

  const pairs = ui['training-pairs'];
  const key = JSON.stringify([trainingDraft.events, names]);
  if (pairs.dataset.selection !== key) {
    pairs.dataset.selection = key;
    pairs.replaceChildren(...trainingDraft.events.map(({mode, brawlers}) => {
      const row = node('div', '', 'training-pair');
      const title = node('div', '', 'training-pair-title');
      title.append(eventLabel(mode), node('span', brawlers.length + ' / ' + maxTrainingBrawlers, 'muted'));
      const picks = node('div', '', 'training-picks');
      for (const name of brawlers) {
        const label = setup.training_brawlers?.[name] || brawlerName(name);
        const button = node('button', '', 'training-pick');
        button.type = 'button';
        button.dataset.trainingMode = mode;
        button.dataset.trainingName = name;
        button.setAttribute('aria-label', 'Remover ' + label + ' de ' + modeName(mode));
        const remove = node('span', '×', 'muted');
        remove.setAttribute('aria-hidden', 'true');
        button.append(gameIcon('brawlers', name, true), document.createTextNode(label), remove);
        picks.append(button);
      }
      row.append(title, picks);
      return row;
    }));
  }
  for (const button of pairs.querySelectorAll('button')) button.disabled = locked;
  const size = trainingDraft.events.reduce((total, row) => total + row.brawlers.length, 0);
  ui['training-plan-count'].textContent = custom && size ? value(size) + (size === 1 ? ' combinação' : ' combinações') : '';
  ui['save-training-plan'].disabled = locked || !trainingDirty || (custom && (!size || !names.length));
  const note = custom && !names.length ? 'Aguardando confirmação do elenco no Samsung.' :
    trainingDirty && custom && !size ? 'Adicione um brawler para salvar.' :
    trainingDirty ? (running ? 'O plano salvo vale a partir do próximo ciclo.' : 'Salve o plano antes de iniciar.') :
    custom ? 'Ajustes do plano personalizado ficam na arena.' : '';
  if (ui['training-plan-state'].textContent !== note) ui['training-plan-state'].textContent = note;
}

function renderTraining() {
  const training = status.circuit?.training || {};
  const validation = status.gameplay?.validation || {};
  const running = ['training', 'waiting', 'throttled', 'storage', 'paused', 'paused-live'].includes(training.phase);
  const custom = training.plan?.kind === 'custom';
  const arena = custom ? training.custom || {} : training;
  renderTrainingPlan(training, running);
  renderAllModeTraining(training.all_modes);
  ui['start-training'].disabled = !online || busy || running || trainingDirty;
  ui['pause-training'].disabled = !online || busy || !running;
  ui['pause-training'].textContent = training.phase === 'paused' || training.manually_paused ? 'Retomar treino' : 'Pausar treino';
  ui['stop-training'].disabled = !online || busy || !running;
  displayMetrics(ui['training-metrics'], [
    ['Estado', trainingPhases[training.phase] || 'Aguardando'], ['Ciclo', value(arena.cycle)],
    ['Simulações/h', value(arena.simulations_per_hour)], ['Processos', value(training.workers || 0)],
    ['Versão no Samsung', short(training.device_policy)], ['Rodada', training.round?.id?.split('T')[0] || '—'],
  ]);
  const focus = arena.focus;
  ui['training-note'].textContent = focus ? (custom ? 'Último ciclo personalizado · ' : 'Treinando ')
    + brawlerName(focus.brawler) + ' · ' + modeName(focus.mode)
    + (arena.optimizer ? ' · ' + arena.optimizer : '')
    + (arena.replay_observations?.episodes ? ' · ' + value(arena.replay_observations.episodes)
      + ' episódios reais analisados' : '') : 'Aguardando o primeiro lote.';
  if (training.phase === 'throttled') ui['training-note'].textContent = 'Simulação em pausa por pressão de captura, latência ou USB.';
  if (training.phase === 'paused-live') ui['training-note'].textContent = training.manually_paused ?
    'A pausa manual continua após a live.' : 'O treino retoma quando o encoder encerrar.';
  if (training.phase === 'storage') ui['training-note'].textContent = 'Simulação em pausa pelo limite de armazenamento.';
  ui['training-extra'].hidden = custom || !training.extras?.focus;
  if (!ui['training-extra'].hidden) ui['training-extra'].textContent =
    'Fila experimental · ' + brawlerName(training.extras.focus.brawler) + ' · ' + modeName(training.extras.focus.mode);
  ui['versions-wrap'].hidden = !training.device_versions?.length;
  if (!ui['versions-wrap'].hidden) options(ui['policy-versions'],
    training.device_versions.map(version => [version, short(version)]));
  ui['rollback-training'].disabled = !canEdit();
  ui['circuit-count'].textContent = validation.total ? validation.done + ' / ' + validation.total + ' certificados' : '—';
  ui['circuit-rows'].replaceChildren(...(validation.pairs || []).map(item => tableRow(
    characterLabel(item.brawler, item.mode, item.name || brawlerName(item.brawler), item.event || modeName(item.mode)),
    value(item.current) + ' / ' + value(validation.goal), value(item.matches),
    item.failure || (item.unavailable ? 'Evento fora da rotação' : '—'),
  )));
  ui['simulation-title'].textContent = custom ? 'Resultados do treino personalizado' : 'Resultados da arena';
  ui['simulation-cycles'].hidden = !custom;
  ui['simulation-adjustments'].hidden = !custom;
  ui['simulation-rows'].replaceChildren(...(arena.results || []).map(item =>
    tableRow(characterLabel(item.brawler, item.mode), value(item.wins), value(item.trials),
      ...(custom ? [value(item.cycles || 0), value(item.adjustments || 0)] : []))));
  const offer = training.offer_detail;
  const field = status.gameplay?.field_check || training.last_field_check;
  const trial = validation.controlled_trial;
  const combatStudy = validation.combat_study;
  const messages = [];
  if (offer) {
    messages.push('Candidata ' + short(offer.version) + ' · ' + modeName(offer.focus?.mode));
    messages.push(value(offer.wins_before) + ' → ' + value(offer.wins_after)
      + ' vitórias na arena · ' + value(offer.samples) + ' por versão');
  }
  if (trial) messages.push('Ensaio no Samsung · ' + trial.attempts + ' / ' + trial.target + ' na etapa atual');
  if (combatStudy) {
    const label = {survival: 'Validação de sobrevivência', control: 'Piloto de mira e paredes'}[combatStudy.focus]
      || 'Validação de combate';
    messages.push(label + ' · ' + combatStudy.covered + ' / ' + combatStudy.total + ' combinações comparadas'
      + ' · ' + combatStudy.confirmed_matches + ' partidas válidas');
    if (Number.isInteger(combatStudy.paired_movement) && combatStudy.paired) {
      messages.push('Movimentação verificada em ' + combatStudy.paired_movement + ' de ' + combatStudy.paired + ' comparações');
    }
    if (combatStudy.passed_events?.length) messages.push('Eventos aprovados · ' + combatStudy.passed_events.map(modeName).join(', '));
    if (combatStudy.focus === 'control') {
      messages.push(combatStudy.paired + ' pares · ' + (combatStudy.passed_slots?.length || 0) + ' perfis aprovados');
      if (combatStudy.pilot_closed && combatStudy.passed_slots?.length) {
        messages.push('Verificação no Samsung · ' + Object.keys(combatStudy.smoke || {}).length + ' / ' + combatStudy.smoke_total);
      }
    }
  }
  if (field) messages.push(field.passed ? 'Versão aprovada no Samsung.' : 'Último ensaio aguardou evidência ou apontou regressão.');
  ui['field-details'].replaceChildren(...(messages.length ? messages : ['Aguardando uma candidata elegível.']).map(text => node('p', text)));
  const impact = training.device_impact || {};
  displayMetrics(ui['impact-metrics'], [
    ['Captura com treino', value(impact.with_training?.fps, ' FPS')], ['Captura sem treino', value(impact.without_training?.fps, ' FPS')],
    ['Visão com treino', value(impact.with_training?.processed_fps, ' FPS')], ['Visão sem treino', value(impact.without_training?.processed_fps, ' FPS')],
    ['Gesto p95 com treino', value(impact.with_training?.gesture_p95, ' ms')],
    ['Gesto p95 sem treino', value(impact.without_training?.gesture_p95, ' ms')],
  ]);
  ui['impact-note'].textContent = 'Amostras com treino ' + value(impact.with_training?.samples || 0)
    + ' · sem treino ' + value(impact.without_training?.samples || 0);
}

function renderAllModeTraining(program) {
  ui['all-mode-training'].hidden = !program;
  if (!program) return;
  displayMetrics(ui['all-mode-totals'], [
    ['Simulados', value(program.simulated) + ' / ' + value(program.simulation_total || program.total)],
    ['No Samsung', value(program.covered || 0) + ' / ' + value(program.total || program.simulation_total)],
    ['Simulações/h', value(program.simulation_rate)],
    ['Modelo em treino', program.model?.version ? short(program.model.version) : 'Coletando evidências'],
  ]);
  ui['all-mode-coverage'].replaceChildren(...(program.modes || []).map(row => tableRow(
    modeName(row.mode), value(row.tested) + ' / ' + value(row.total), value(row.verified)
  )));
  const history = Object.entries(program.returns || {}).map(([key, row]) => {
    const [mode, brawler] = key.split('/');
    return {...row, mode, brawler};
  });
  const names = [...new Set(history.map(row => row.brawler))].sort();
  const picker = ui['all-mode-brawler'];
  const name = picker.value;
  if (picker.dataset.portfolioOptions !== JSON.stringify(names)) {
    options(picker, [['', 'Todos os brawlers'], ...names.map(key => [key, brawlerName(key)])], name);
    picker.dataset.portfolioOptions = JSON.stringify(names);
  }
  const rows = history.filter(row => !picker.value || picker.value === row.brawler).sort((a, b) =>
    Number(b.established) - Number(a.established) || b.rate - a.rate || b.matches - a.matches);
  ui['all-mode-returns'].replaceChildren(...rows.slice(0, 24).map(row => tableRow(
    brawlerName(row.brawler), modeName(row.mode), value(row.matches),
    (row.rate > 0 ? '+' : '') + value(row.rate) + (row.established ? '' : ' · em avaliação'),
    row.best_map ? row.best_map.map + ' · ' + signed(row.best_map.rate) + '/h' : '—'
  )));
}

ui['all-mode-brawler'].addEventListener('change', () => renderAllModeTraining(status.circuit?.training?.all_modes));

function renderBotHealth(health) {
  ui['bot-health'].hidden = !health;
  if (!health) return;
  const incident = health.incident;
  const action = health.last_action;
  const backup = health.backup || {};
  const codex = health.codex || {};
  const stages = {blocked: 'Aguardando recuperação', reopening: 'Reabrindo o jogo', recovered: 'Recuperado'};
  const codexLabels = {monitoring: 'Monitorando', watching: 'Verificando possível trava',
    called: 'Investigando', completed: 'Chamado concluído', error: 'Falha no chamado', idle: 'Em espera'};
  const backupLabels = {waiting_live: 'Aguardando fim da live', storage: 'Aguardando espaço',
    retry: 'Nova tentativa pendente', published: 'Publicado', up_to_date: 'Atualizado'};
  const telegramLabels = {ready: 'Pareado', retry: 'Envio pendente', unpaired: 'Aguardando pareamento'};
  displayMetrics(ui['bot-health-metrics'], [
    ['Recuperação', stages[incident?.phase] || (health.screen ? 'Verificando tela' : 'Em espera')],
    ['Tela observada', lobbyNames[health.screen] || health.screen || '—'],
    ['Sem avanço', health.screen ? value(health.seconds, ' s') : '—'],
    ['Tentativas locais', value(health.retries)],
    ['Telegram', telegramLabels[health.telegram] || '—'],
    ['Codex', codexLabels[codex.phase] || 'Em espera'],
    ['Backup diário', backupLabels[backup.state] || 'Aguardando'],
  ]);
  ui['bot-health-note'].textContent = [incident?.detail,
    codex.summary,
    action ? 'Última ação confirmada · ' + (lobbyNames[action.action] || action.action) + ' · ' + value(action.seconds, ' s') : '',
    backup.confirmed_at ? 'GitHub · ' + datetime.format(new Date(backup.confirmed_at * 1000)) : ''].filter(Boolean).join(' · ');
  const history = (health.recent || []).slice().reverse();
  ui['bot-health-history'].hidden = !history.length;
  ui['bot-health-incidents'].replaceChildren(...history.map(row =>
    node('li', [datetime.format(new Date(row.at * 1000)), '#' + row.id,
      stages[row.phase] || row.phase, lobbyNames[row.screen] || row.screen, row.detail].filter(Boolean).join(' · '))));
}

function renderStatus() {
  const health = JSON.stringify([online, status.lobby_health]);
  if (health !== lastHealth) {
    renderBotHealth(status.lobby_health);
    lastHealth = health;
  }
  const total = status.account_trophies;
  const totalValue = value(total?.value);
  if (ui['account-trophies'].textContent !== totalValue) ui['account-trophies'].textContent = totalValue;
  const reading = total ? 'Leitura do lobby em ' + datetime.format(new Date(total.observed_at * 1000))
    : 'Aguardando a primeira leitura do lobby.';
  ui['open-trophies'].title = reading;
  ui['open-trophies'].setAttribute('aria-label', 'Troféus da conta, ' + totalValue + '. ' + reading);
  if (ui['trophy-freshness'].textContent !== reading) ui['trophy-freshness'].textContent = reading;
  const ready = online && status.phone === 'ready';
  const game = status.gameplay || {};
  const live = status.live || {};
  const liveState = live.state || 'inactive';
  const battery = status.battery?.percent;
  indicator(ui['usb-status'], ready ? 'USB conectado' : online ? 'Aguardando' : 'Sem conexão', ready ? 'good' : 'warn');
  indicator(ui['battery-status'], value(battery, '%'), battery < 10 ? 'bad' : status.battery_wait ? 'warn' : '');
  const ubuntuBattery = status.ubuntu_battery;
  const ubuntuState = {charging: 'Carregando', discharging: 'Descarregando',
    full: 'Carga completa', 'not-charging': 'Sem recarga'}[ubuntuBattery?.state] || 'Estado indisponível';
  indicator(ui['ubuntu-battery-status'], ubuntuBattery ? `${ubuntuBattery.percent}% · ${ubuntuState}` : 'Indisponível');
  indicator(ui['bot-status'], online ? phases[status.phase] || 'Parado' : '—',
    online && status.phase === 'running' ? 'good' : online && status.phase === 'paused' ? 'warn' : '');
  indicator(ui['live-status'], online ? liveStates[liveState] || liveState : '—',
    liveState === 'active' ? 'good' : liveState === 'failed' ? 'bad' : '');
  indicator(ui['samsung-glance'], value(battery, '%'), battery < 10 ? 'bad' : '');
  indicator(ui['ubuntu-glance'], value(ubuntuBattery?.percent, '%'), ubuntuBattery?.state === 'charging' ? 'good' : '');
  ui['usb-glance'].classList.toggle('good', ready);
  ui['live-glance'].classList.toggle('bad', liveState === 'active');
  ui['device-note'].textContent = ready ? [
    status.silenced ? 'Aparelho mudo' : '', status.display === 'off' ? 'Tela física apagada' : '',
    status.capture_fps ? value(Math.round(status.capture_fps), ' FPS') : '',
  ].filter(Boolean).join(' · ') : status.detail || 'Aguardando o Samsung.';
  ui['video-viewport'].classList.toggle('accepts-touch', online && !!status.control);
  ui['open-game'].hidden = !online || status.phone !== 'standby' || (status.battery_wait && !status.battery_wait.ready);
  const title = game.brawler ? [game.brawler, brawlerName(game.brawler), game.mode].join('/') : '';
  const note = status.error || (status.battery_wait
    ? 'Aguardando o Samsung carregar até ' + status.battery_wait.target + '%.'
    : [game.notice,
      game.last_result ? 'Último resultado · ' + (resultNames[game.last_result] || game.last_result) : ''].filter(Boolean).join(' · '));
  if (ui['match-title'].dataset.title !== title) {
    ui['match-title'].replaceChildren(...(title ? [characterLabel(game.brawler, game.mode)] : []));
    ui['match-title'].dataset.title = title;
  }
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
    if (document.hidden) return;
    const full = activeTab === 'training';
    status = await api(full ? '/api/status' : '/api/status?view=compact');
    online = true;
    const now = Date.now();
    if ((activeTab === 'gameplay' || activeTab === 'training') && now >= nextSetup && !busy) {
      nextSetup = now + 9000;
      const revision = setupRevision;
      const data = await api('/api/setup');
      const payload = JSON.stringify(data);
      if (!busy && revision === setupRevision && payload !== setupPayload) {
        applySetup(data);
        setupPayload = payload;
      }
    }
    if (activeTab === 'performance' && now >= nextPerformance) {
      nextPerformance = now + 15000;
      refreshPerformance();
    }
  } catch {
    online = false;
  } finally {
    if (!document.hidden) {
      renderStatus();
      if (activeTab === 'shorts' && shorts) shorts.then(panel => panel.refresh()).catch(moduleError);
      if (activeTab === 'trophies' && trophies) trophies.then(panel => panel.refresh()).catch(moduleError);
      if (activeTab === 'gameplay' && shorts) shorts.then(panel => panel.telegramPoll()).catch(moduleError);
    }
    setTimeout(watch, document.hidden ? 2400 : 1700);
  }
}

let modeVisualKey = '';

function renderModeVisual(modes) {
  const data = modes.filter(item => Number.isFinite(item.trophies_per_hour));
  const key = JSON.stringify(data.map(item => [item.mode, modeName(item.mode), item.trophies_per_hour,
    item.trophies_per_match, item.wins, item.losses]));
  if (key === modeVisualKey) return;
  modeVisualKey = key;
  ui['mode-visual'].hidden = !data.length;
  const values = data.map(item => item.trophies_per_hour);
  const min = Math.min(0, ...values);
  const range = Math.max(0, ...values) - min || 1;
  const zero = -min / range * 100;
  const rows = data.sort((a, b) => b.trophies_per_hour - a.trophies_per_hour).map(item => {
    const rate = item.trophies_per_hour;
    const row = node('li', '', 'mode-row');
    row.title = modeName(item.mode) + ' · ' + signed(rate) + ' troféus/h em jogo · '
      + value(item.wins) + ' vitórias · ' + value(item.losses) + ' derrotas';
    const bar = node('span', '', rate < 0 ? 'mode-track negative' : 'mode-track');
    bar.setAttribute('aria-hidden', 'true');
    bar.style.setProperty('--zero', zero + '%');
    bar.style.setProperty('--from', (Math.min(0, rate) - min) / range * 100 + '%');
    bar.style.setProperty('--length', Math.abs(rate) / range * 100 + '%');
    row.append(eventLabel(item.mode), bar, node('span', signed(rate), 'mode-value'));
    return row;
  });
  ui['mode-visual-rows'].replaceChildren(...rows);
}

async function refreshPerformance() {
  const request = ++performanceRequest;
  const form = ui['performance-filters'];
  const query = new URLSearchParams(new FormData(form));
  try {
    const data = await api('/api/performance?' + query);
    if (request !== performanceRequest || activeTab !== 'performance') return;
    const roundLabels = {all: 'Todo o histórico', current: 'Atual', validation: 'Validação', 'validation-quality': 'Validação de qualidade'};
    options(form.elements.round, data.rounds.map(name => [name, roundLabels[name] || name.replace('circuit-top3-', '')]));
    for (const [key, filter] of Object.entries(data.filters)) {
      const label = key === 'mode' ? modeName : key === 'brawler' ? brawlerName : key === 'version' ? short : value => value;
      options(form.elements[key], [['', 'Todos'], ...filter.map(item => [item, label(item)])]);
    }
    const summary = data.summary;
    displayMetrics(ui['performance-metrics'], [
      ['Partidas confirmadas', value(summary.confirmed) + ' / ' + value(summary.matches)],
      ['Taxa de vitória', summary.confirmed ? value(Math.round(100 * summary.wins / summary.confirmed), '%') : '—'],
      ['Saldo de troféus', summary.trophy_matches ? signed(summary.trophy_delta) : '—'],
      ['Troféus por hora em jogo', value(summary.trophies_per_hour)],
    ]);
    displayMetrics(ui['performance-details-metrics'], [
      ['Vitórias válidas', value(summary.qualified)], ['Melhor sequência', value(summary.best_streak)],
      ['Troféus por partida', value(summary.trophies_per_match)],
      ['Gols / gemas', value(summary.goals) + ' / ' + value(summary.gems)],
      ['Abates / mortes', summary.stat_matches ? value(summary.kills) + ' / ' + value(summary.deaths) : '—'],
      ['Super / acessório / hiper', [summary.supers, summary.gadgets, summary.hypercharges].map(count => value(count)).join(' / ')],
      ['Gesto p95', value(summary.reaction_ms, ' ms')],
      ['Exposição a áreas', summary.area_samples ? value(summary.area_exposure_ms / 1000, ' s') : '—'],
      ['Saída de áreas p95', value(summary.area_escape_p95, ' ms')],
    ]);
    ui['performance-export'].href = '/api/performance/audit.csv?' + query;
    ui['performance-coverage'].hidden = !data.unclassified;
    ui['performance-coverage'].textContent = value(data.unclassified, ' partidas históricas com modo desconhecido.');
    const deathRate = side => {
      const deaths = side.signals.morte;
      return deaths ? deaths.count + ' / ' + deaths.samples : '—';
    };
    const objective = item => {
      if (item.mode === 'brawl-ball' && item.goal_matches) return value(item.goals, ' gols');
      if (item.mode === 'showdown-trio' && item.second) return value(item.second, ' em 2º');
      if (item.mode === 'gem-grab' && item.gem_matches) return value(item.gems, ' gemas');
      if (item.mode === 'hot-zone' && item.zone_ms != null) return value(item.zone_ms / 1000, ' s na zona');
      return item.stat_matches ? value(item.kills, ' abates') : '—';
    };
    const modes = data.modes || [];
    renderModeVisual(modes);
    ui['mode-performance'].hidden = !modes.length;
    ui['mode-performance-rows'].replaceChildren(...modes.map(item =>
      tableRow(modeName(item.mode), value(item.wins), value(item.losses),
        item.trophy_matches ? signed(item.trophy_delta) : '—',
        value(item.trophies_per_match), value(item.trophies_per_hour), objective(item),
        [deathRate(item.contrast.win), deathRate(item.contrast.loss)].join(' · '))));
    const versions = data.versions || [];
    ui['version-performance'].hidden = !versions.length;
    ui['version-performance-rows'].replaceChildren(...versions.map(item =>
      tableRow(modeName(item.mode) + ' · ' + short(item.version), value(item.confirmed), value(item.wins),
        value(item.trophies_per_match))));
    const areaPairs = (data.pairs || []).filter(item => item.area_samples);
    ui['area-report'].hidden = !areaPairs.length;
    ui['area-rows'].replaceChildren(...areaPairs.map(item =>
      tableRow(characterLabel(item.brawler, item.mode), value(item.area_samples),
        value(item.area_exposure_ms / 1000, ' s'), value(item.area_deaths), value(item.area_escape_p95, ' ms'))));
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
      const detail = [item.map, datetime.format(new Date(item.at * 1000))].filter(Boolean).join(' · ');
      const match = characterLabel(item.brawler, item.mode, brawlerName(item.brawler), modeName(item.mode), detail);
      return tableRow(match, item.confirmed ? resultNames[item.result] || item.result : 'Inconclusivo',
        signed(item.trophy_delta), item.scenes.length ? replay : '—');
    }));
    ui['lobby-empty'].hidden = !!data.lobby.length;
    ui['lobby-table'].hidden = !data.lobby.length;
    ui['lobby-rows'].replaceChildren(...data.lobby.map(item => tableRow(lobbyNames[item.action] || item.action,
      item.confirmed + ' / ' + item.samples + (item.unavailable ? ' · ' + item.unavailable + ' fora da rotação' : ''),
      value(item.seconds_p95, ' s'))));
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
  syncDecisions();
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

function drawDecision(data) {
  const map = ui['decision-chart'];
  const ctx = map.getContext('2d');
  const w = map.width, h = map.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#f0eafa';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#d5cfdf';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x < w; x += w / 12) { ctx.moveTo(x, 0); ctx.lineTo(x, h); }
  for (let y = 0; y < h; y += h / 7) { ctx.moveTo(0, y); ctx.lineTo(w, y); }
  ctx.stroke();
  ui['decision-state'].textContent = data ? modeName(data.mode) + ' · ' + brawlerName(data.brawler) : 'Aguardando partida';
  ui['decision-action'].textContent = data?.action || 'A próxima decisão aparece durante a partida.';
  ui['decision-suggested'].textContent = data?.model && data.suggestion
    ? (data.evaluation ? 'Modelo em campo · ' : 'Modelo em observação · ') + data.suggestion : '';
  ui['decision-meta'].textContent = data ? [
    data.blocked ? 'Linha bloqueada ou incerta' : null,
    data.executed ? 'Gesto enviado' : null,
    Number.isFinite(data.latency_ms) ? data.latency_ms + ' ms de latência' : null,
    data.model ? 'Rede ' + short(data.model) : null,
  ].filter(Boolean).join(' · ') : '';
  const options = data?.options?.length > 1 ? data.options : [];
  ui['decision-options'].hidden = options.length === 0;
  ui['decision-options'].replaceChildren(...options.map((option, index) => {
    const item = node('li');
    item.append(node('span', option.action));
    if (Number.isFinite(option.score)) {
      const score = node('meter');
      score.min = 0;
      score.max = 1;
      score.value = option.score;
      score.setAttribute('aria-label', 'Pontuação da opção ' + (index + 1));
      item.append(score, node('span', Math.round(option.score * 100) + '%', 'decision-score'));
    }
    return item;
  }));
  if (!data?.own) return;
  const to = ([x, y]) => [Math.max(0, Math.min(w, x * w)), Math.max(0, Math.min(h, y * h))];
  const dot = (p, color, radius, ring = false) => {
    const [x, y] = to(p);
    ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    if (ring) ctx.stroke(); else ctx.fill();
  };
  const line = (p, color, dashed) => {
    if (!p) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash(dashed ? [5, 4] : []);
    ctx.beginPath(); ctx.moveTo(...to(data.own)); ctx.lineTo(...to(p)); ctx.stroke();
    ctx.setLineDash([]);
  };
  line(data.move, '#633baf', false);
  line(data.target, data.blocked ? '#7d4a0a' : '#a51232', true);
  (data.allies || []).forEach(p => dot(p, '#286a1b', 5));
  (data.enemies || []).forEach(p => dot(p, '#a51232', 5));
  dot(data.own, '#633baf', 7);
  if (data.target) dot(data.target, '#a51232', 10, true);
  if (data.move) dot(data.move, '#633baf', 4, true);
}

function syncDecisions() {
  const wanted = activeTab === 'gameplay' && !document.hidden && decisionVisible && ui['decision-monitor'].open;
  clearTimeout(decisionTimer);
  if (!wanted) {
    const old = decisionSocket;
    decisionSocket = undefined;
    old?.close();
    return;
  }
  if (decisionSocket) return;
  const protocol = location.protocol === 'https:' ? 'wss://' : 'ws://';
  const channel = new WebSocket(protocol + location.host + '/ws?view=decisions');
  decisionSocket = channel;
  channel.addEventListener('message', event => {
    if (decisionSocket !== channel || typeof event.data !== 'string') return;
    try { drawDecision(JSON.parse(event.data).decision); } catch {}
  });
  channel.addEventListener('close', () => {
    if (decisionSocket !== channel) return;
    decisionSocket = undefined;
    drawDecision(null);
    decisionTimer = setTimeout(syncDecisions, 1800);
  });
}

ui['decision-monitor'].addEventListener('toggle', syncDecisions);
if ('IntersectionObserver' in window) {
  new IntersectionObserver(entries => {
    decisionVisible = entries[0].isIntersecting;
    syncDecisions();
  }).observe(ui['decision-monitor']);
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
ui['open-trophies'].addEventListener('click', () => setTab('trophies', true));
const telegramDetails = ui['telegram-pair'].closest('details');
telegramDetails?.addEventListener('toggle', () => {
  if (telegramDetails.open) loadShorts().catch(moduleError);
});
setTimeout(loadGameIcons, 350);
updateBrawlerPreview();
renderQueue();
setTab(window.location.hash.slice(1) || 'gameplay');
watch();

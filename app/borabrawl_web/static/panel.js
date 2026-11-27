const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(node => [node.id, node]));
const phases = {stopped: 'Parado', starting: 'Iniciando', running: 'Em execução', pausing: 'Pausando', paused: 'Pausado', stopping: 'Encerrando'};
let status = {phone: 'connecting', phase: 'stopped', control: false};
let setup;
let dirty = false;
let busy = false;
let online = true;
let socket;
let currentFrame;
let drawing = false;
let pointer;
let lastQueueSync = 0;
let savedMode;
let renderedValidation;
let renderedTraining;

async function api(path, method = 'GET', body) {
  const response = await fetch(path, {method, headers: body ? {'Content-Type': 'application/json'} : {}, body: body && JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'O painel encontrou um problema.');
  return data;
}

function feedback(message = '', error = false) {
  ui.feedback.textContent = message;
  ui.feedback.dataset.error = error;
}

function canEdit() {
  return online && setup && status.phase === 'stopped' && !busy;
}

function renderValidation(validation) {
  const pairs = validation?.pairs || [];
  ui['validation-progress'].hidden = !online || !pairs.length;
  if (renderedValidation === validation && (!pairs.length || setup)) return;
  renderedValidation = validation;
  const names = new Map((setup?.brawlers || []).map(name =>
    [name.toLowerCase().replace(/[^a-z0-9]/g, ''), name]));
  const labels = {complete: 'Aprovado', active: 'Em teste', pending: 'Pendente'};
  ui['validation-pairs'].replaceChildren(...pairs.map(pair => {
    const row = document.createElement('li');
    const name = pair.name || names.get(pair.brawler) || pair.brawler;
    const mode = pair.event || setup?.modes?.[pair.mode] || (pair.mode === 'brawl-ball' ? 'Fute-Brawl' : 'Combate Triplo');
    const wins = validation.goal || validation.wins_required;
    const pairStatus = pair.status || (pair.best === wins ? 'complete' :
      validation.active?.brawler === pair.brawler && validation.active?.mode === pair.mode ? 'active' : 'pending');
    const streak = pairStatus === 'complete' ? `${wins}/${wins} válidas`
      : `${pair.current}/${wins} · melhor ${pair.best}/${wins}`;
    const games = pair.confirmed_games ?? pair.matches;
    const victories = pair.confirmed_wins ?? pair.wins;
    const results = games ? ` · ${victories}/${games} vitórias` : '';
    const trophies = pair.trophy_readings ? ` · ${pair.trophy_delta > 0 ? '+' : ''}${pair.trophy_delta} troféus` : '';
    row.dataset.status = pairStatus;
    row.textContent = `${name} · ${mode} · ${pair.unavailable ? 'Aguardando rotação' : labels[pairStatus]} · ${streak}${results}${trophies}`;
    if (pair.failure && pairStatus !== 'complete') {
      const detail = document.createElement('small');
      detail.textContent = pair.failure;
      row.append(detail);
    }
    if (validation.goal && pairStatus === 'complete' && pair.proof?.length) {
      const detail = document.createElement('small');
      detail.textContent = pair.proof.map(proof => [proof.map, proof.own_goals > 0 && `${proof.own_goals} gol(s)`,
        proof.own_gems_collected > 0 && `${proof.own_gems_collected} gema(s)`,
        proof.statistics && `${proof.statistics.eliminations} abate(s), ${proof.statistics.deaths} morte(s)`]
        .filter(Boolean).join(' · ')).join(' | ');
      row.append(detail);
    }
    return row;
  }));
}

function renderTraining(circuit) {
  const training = circuit?.training;
  ui['circuit-training'].hidden = !online || !training;
  if (!training || renderedTraining === training) return;
  renderedTraining = training;
  const phases = {training: 'Simulando', waiting: 'Entre ciclos', throttled: 'Pausado para proteger a partida',
    error: 'Aguardando nova tentativa', storage: 'Pausado por espaço em disco', complete: 'Circuito concluído'};
  const title = training.arena ? 'Arena reativa' : 'Treino offline';
  ui['circuit-training-summary'].textContent = `${title} · ciclo ${training.cycle} · ${phases[training.phase] || 'Aguardando'}`;
  const change = training.accepted?.scope ? `Ajuste validado na simulação · ${training.accepted.scope}` : '';
  const speed = training.simulations_per_hour ? `${training.simulations_per_hour.toLocaleString('pt-BR')} simulações/h no circuito.` : '';
  const extras = training.extras?.cycle ? `Fila experimental no ciclo ${training.extras.cycle}.` : '';
  const impact = Object.entries(training.device_impact || {}).map(([key, value]) =>
    `Em partida ${key === 'with_training' ? 'com' : 'sem'} treino · ${value.fps} FPS USB · gesto p95 ${value.gesture_p95} ms (${value.samples} amostras).`);
  const lobbyBenchmark = Object.entries(training.usb_benchmark?.conditions || {}).map(([key, value]) =>
    `Teste USB fora de partida ${key === 'with_training' ? 'com' : 'sem'} treino · ${value.fps} FPS · gesto p95 ${value.gesture_p95} ms.`);
  const checkpoint = training.monitor?.at
    ? `Última checagem às ${new Date(training.monitor.at * 1000).toLocaleTimeString('pt-BR', {hour: '2-digit', minute: '2-digit'})}.` : '';
  ui['circuit-training-note'].textContent = [change, speed, extras, checkpoint, ...impact, ...lobbyBenchmark,
    !circuit.venue_ready && 'Validação em partidas aguardando ambiente autorizado.']
    .filter(Boolean).join(' ');
  ui['circuit-training-pairs'].replaceChildren(...training.results.map(result => {
    const row = document.createElement('li');
    const mode = setup?.modes?.[result.mode] || result.mode;
    const series = Number.isInteger(result.series) ? ` · ${result.series}/${Math.floor(result.trials / 2)} séries simuladas` : '';
    row.textContent = `${mode} · ${result.brawler} · ${result.qualified}/${result.trials} cenários válidos${series}`;
    return row;
  }));
}

function renderCircuitRoster(validation) {
  const mode = validation?.active?.mode || setup.mode;
  const brawlers = (validation?.pairs || []).filter(pair => pair.mode === mode);
  const roster = brawlers.map(pair => pair.name).join(', ');
  ui.mode.value = mode;
  if (ui.queue.dataset.circuitRoster === roster) return;
  ui.queue.dataset.circuitRoster = roster;
  ui.add.hidden = true;
  ui.empty.hidden = brawlers.length > 0;
  ui.empty.textContent = 'Aguardando o elenco do circuito.';
  ui.queue.replaceChildren(...brawlers.map(pair => {
    const item = document.createElement('li');
    item.className = 'queue-item';
    const name = document.createElement('strong');
    name.textContent = pair.name;
    item.append(name);
    return item;
  }));
}

function renderStatus() {
  const ready = online && status.phone === 'ready';
  const standby = online && status.phone === 'standby';
  const locked = online && status.phone === 'locked';
  const hasVideo = ready && currentFrame;
  const manual = hasVideo && status.control;
  ui['usb-light'].dataset.active = ready || standby || locked;
  const usbLabel = locked ? 'Samsung bloqueado' : ready || standby ? 'Samsung via USB' : 'Samsung indisponível';
  ui['usb-label'].textContent = online ? usbLabel : 'Sessão desconectada';
  const battery = online ? status.battery : null;
  const charge = {charging: 'carregando', full: 'carregada', discharging: 'descarregando', 'not-charging': 'sem carregar'};
  ui.battery.textContent = battery && Number.isInteger(battery.percent)
    ? `Bateria ${battery.percent}%${charge[battery.state] ? ` · ${charge[battery.state]}` : ''}`
    : 'Bateria indisponível';
  ui.battery.parentElement.dataset.low = Boolean(battery && battery.percent < 10);
  ui['charge-meter'].hidden = !battery || !Number.isInteger(battery.percent);
  if (!ui['charge-meter'].hidden) ui['charge-meter'].value = battery.percent;
  const display = {off: 'Tela física apagada', minimum: 'Brilho físico no mínimo'}[status.display];
  ui['display-state'].hidden = !online || !display;
  ui['display-state'].textContent = display || '';
  const charging = status.battery_wait;
  const shutdown = {finishing: 'Bateria baixa. Encerrando após a partida.', stopping: 'Encerrando a live por bateria baixa.',
    ended: 'Live encerrada por bateria baixa.'}[status.battery_shutdown];
  const batteryNotice = [shutdown, charging && `Pausa para recarga até ${charging.target}%.`]
    .filter(Boolean).join(' ');
  ui['battery-shutdown'].textContent = batteryNotice;
  ui['battery-shutdown'].hidden = !online || !batteryNotice;
  ui.mute.hidden = !online || !status.silenced;
  ui.phase.textContent = online ? (phases[status.phase] || phases.stopped) : 'Desconectado';
  ui['run-light'].dataset.active = online && status.phase === 'running';
  ui.ips.hidden = !online || !Number.isFinite(status.ips);
  if (!ui.ips.hidden) ui.ips.textContent = `${status.ips.toFixed(1)} IPS`;
  ui['match-intent'].hidden = !online || !status.match_intent;
  ui['match-intent'].textContent = status.match_intent || '';
  const gameplay = status.gameplay || {};
  const mode = setup?.modes?.[gameplay.mode];
  const goal = gameplay.goal;
  const progress = gameplay.notice || (mode ? [mode, gameplay.map, gameplay.brawler,
    goal?.brawler === gameplay.brawler ? `${goal.progress}/${goal.target}` : null].filter(Boolean).join(' · ') : '');
  const validation = gameplay.validation;
  const streaks = validation ? `${validation.done ?? validation.completed}/${validation.total} sequências aprovadas` : '';
  const trial = validation?.controlled_trial;
  const study = trial ? `Ensaio ${trial.group === 'reference' ? 'da referência' : 'da candidata'} · ${trial.attempts}/${trial.target}` : '';
  ui['match-progress'].textContent = [progress, streaks, study].filter(Boolean).join(' · ');
  ui['match-progress'].hidden = !online || !(progress || streaks);
  renderValidation(validation);
  renderTraining(status.circuit);
  if (setup?.circuit) renderCircuitRoster(validation);
  ui['continue-review'].hidden = !online || !gameplay.review_required;
  ui['continue-review'].disabled = busy || status.phase !== 'running';
  const live = status.live || {};
  ui['stream-health'].hidden = !online || !live.profile;
  ui['stream-health'].textContent = live.profile
    ? `Live ${live.profile} · ${live.fps} FPS · ${live.encoded_mbps} Mb/s` : '';
  ui.screen.hidden = !hasVideo;
  ui['screen-message'].hidden = Boolean(hasVideo);
  ui['screen-message'].textContent = online ? (ready ? 'Aguardando o vídeo pela USB.' : status.detail || 'Procurando o Samsung.') : 'Abra o túnel SSH e inicie o BoraBrawl no Ubuntu.';
  ui['screen-mode'].textContent = manual ? 'Toque e arraste' : hasVideo ? 'Ao vivo' : 'Aguardando vídeo';
  ui.viewport.classList.toggle('manual', Boolean(manual));
  ui.start.disabled = !ready || !canEdit() || !(setup.validation || setup.queue.length)
    || ['finishing', 'stopping'].includes(status.battery_shutdown) || Boolean(charging)
    || (setup.validation && (!battery || battery.percent < 10)) || Boolean(status.circuit && !status.circuit.venue_ready);
  ui['open-game'].hidden = !standby || Boolean(status.circuit && !status.circuit.venue_ready);
  ui['open-game'].disabled = busy || !standby || (charging && !charging.ready);
  ui.pause.disabled = !ready || busy || !['paused', 'running'].includes(status.phase)
      || status.battery_shutdown === 'stopping' || Boolean(charging) || (status.battery_shutdown === 'finishing' && status.phase !== 'paused');
  ui.pause.textContent = status.phase === 'paused' ? 'Retomar' : 'Pausar';
  ui.stop.disabled = !online || busy || (['stopped', 'stopping'].includes(status.phase) && !charging?.resume);
  const editable = canEdit() && !setup.validation;
  ui.mode.disabled = !editable;
  ui.brawler.disabled = !editable;
  ui['add-brawler'].disabled = !editable || !ui.brawler.value;
  ui.save.disabled = !editable || !dirty;
  for (const input of ui.queue.querySelectorAll('button, input, select')) {
    input.disabled = !editable || input.dataset.boundary === 'true';
  }
  if (!manual && pointer) endPointer();
}

function markDirty() {
  dirty = true;
  renderStatus();
}

function queueButton(text, label, click, boundary = false) {
  const button = document.createElement('button');
  button.className = 'secondary';
  button.textContent = text;
  button.setAttribute('aria-label', label);
  button.title = label;
  button.dataset.boundary = boundary;
  button.addEventListener('click', click);
  return button;
}

function queueNumber(row, field, label, min, changed) {
  const wrapper = document.createElement('label');
  wrapper.textContent = label;
  const input = document.createElement('input');
  input.type = 'number';
  input.min = min;
  input.max = '100000';
  input.value = row[field] ?? 0;
  input.setAttribute('aria-label', `${label} de ${row.brawler}`);
  input.addEventListener('change', () => {
    row[field] = Math.max(min, Math.min(100000, Math.trunc(input.valueAsNumber || 0)));
    input.value = row[field];
    changed();
    markDirty();
  });
  wrapper.append(input);
  return wrapper;
}

function goalSelector(row) {
  const label = document.createElement('label');
  label.textContent = 'Meta por';
  const select = document.createElement('select');
  select.setAttribute('aria-label', `Tipo de meta de ${row.brawler}`);
  if (!row.goal_kind) select.append(new Option(row.type === 'wins' ? 'Vitórias acumuladas' : 'Total de troféus', ''));
  select.append(...Object.entries(setup.goal_kinds).map(([value, text]) => new Option(text, value)));
  select.value = row.goal_kind || '';
  select.addEventListener('change', () => {
    row.goal_kind = select.value || null;
    row.progress = row.unchecked = 0;
    redrawQueue();
    markDirty();
  });
  label.append(select);
  return label;
}

function redrawQueue() {
  if (setup.circuit) {
    renderStatus();
    return;
  }
  delete ui.queue.dataset.circuitRoster;
  ui.empty.hidden = setup.queue.length > 0;
  ui.empty.textContent = setup.validation ? 'O elenco será conferido no Samsung ao iniciar.' : 'Adicione um brawler para iniciar.';
  ui.add.hidden = Boolean(setup.validation);
  ui.queue.replaceChildren(...setup.queue.map((row, index) => {
    const item = document.createElement('li');
    item.className = 'queue-item';
    const title = document.createElement('div');
    title.className = 'queue-title';
    const name = document.createElement('strong');
    name.textContent = setup.brawlers.find(item => item.toLowerCase().replace(/[^a-z0-9]/g, '') ===
      row.brawler.toLowerCase().replace(/[^a-z0-9]/g, '')) || row.brawler;
    const buttons = document.createElement('div');
    buttons.className = 'queue-controls';
    function move(offset) {
      const destination = index + offset;
      [setup.queue[index], setup.queue[destination]] = [setup.queue[destination], setup.queue[index]];
      redrawQueue();
      markDirty();
    }
    buttons.append(
      queueButton('↑', `Subir ${row.brawler}`, () => move(-1), index === 0),
      queueButton('↓', `Descer ${row.brawler}`, () => move(1), index === setup.queue.length - 1),
      queueButton('×', `Remover ${row.brawler}`, () => {
        setup.queue.splice(index, 1);
        redrawQueue();
        markDirty();
      }),
    );
    title.append(name);
    if (!setup.validation) title.append(buttons);
    item.append(title);
    if (setup.validation) return item;
    const fields = document.createElement('div');
    fields.className = 'queue-fields';
    const progress = document.createElement('p');
    progress.className = 'queue-progress';
    function updateProgress() {
      const amount = row.goal_kind ? (setup.mode === savedMode ? row.progress || 0 : 0) : row[row.type] || 0;
      const unit = (row.goal_kind || row.type) === 'wins' ? 'vitórias' : 'troféus';
      progress.textContent = `${amount} de ${row.push_until} ${unit}${row.unchecked ? ' · saldo a conferir' : ''}`;
    }
    fields.append(goalSelector(row), queueNumber(row, 'push_until', 'Quantidade', 1, updateProgress));
    updateProgress();
    item.append(fields, progress);
    return item;
  }));
  renderStatus();
}

function renderSetup(data) {
  const priorBrawler = ui.brawler.value;
  setup = data;
  savedMode = data.mode;
  renderedTraining = renderedValidation = undefined;
  dirty = false;
  ui['setup-title'].textContent = data.circuit ? 'Circuito por evento' : 'Fila de partidas';
  ui.mode.replaceChildren(...Object.entries(data.modes).map(([value, label]) => new Option(label, value)));
  ui.mode.value = data.mode;
  ui['mode-hint'].textContent = data.circuit ? 'Três brawlers por evento. Cada combinação exige duas partidas válidas seguidas.' : data.validation
    ? 'Primeiro, Fute-Brawl com ao menos um gol do bot em cada vitória. Depois, Combate Triplo com primeiro lugar, ao menos um abate do bot e zero mortes. São três partidas válidas seguidas por brawler em cada evento.'
    : '';
  ui['mode-hint'].hidden = !data.validation;
  ui.brawler.replaceChildren(new Option('Escolher brawler', ''), ...data.brawlers.map(name => new Option(name, name)));
  ui.brawler.value = priorBrawler;
  redrawQueue();
}

async function saveSetup() {
  renderSetup(await api('/api/setup', 'PUT', setup));
}

async function act(handler) {
  if (busy) return;
  busy = true;
  feedback();
  renderStatus();
  try { await handler(); }
  catch (error) { feedback(error.message, true); }
  finally { busy = false; renderStatus(); }
}

async function bot(action) {
  return act(async () => {
    if (action === 'start' && dirty) await saveSetup();
    status = await api(`/api/bot/${action}`, 'POST');
  });
}

ui.mode.addEventListener('change', () => {
  setup.mode = ui.mode.value;
  redrawQueue();
  markDirty();
});
ui.brawler.addEventListener('change', renderStatus);
ui.add.addEventListener('submit', event => {
  event.preventDefault();
  if (!canEdit() || !ui.brawler.value) return;
  setup.queue.push({brawler: ui.brawler.value, push_until: 25, trophies: 0, wins: 0, goal_kind: 'trophies-earned'});
  ui.brawler.value = '';
  redrawQueue();
  markDirty();
});
ui.save.addEventListener('click', () => act(async () => { await saveSetup(); feedback('Plano salvo.'); }));
ui.start.addEventListener('click', () => bot('start'));
ui.pause.addEventListener('click', () => bot(status.phase === 'paused' ? 'resume' : 'pause'));
ui.stop.addEventListener('click', () => bot('stop'));
ui['continue-review'].addEventListener('click', () => bot('review-continue'));
ui['open-game'].addEventListener('click', () => act(async () => { await api('/api/game/open', 'POST'); }));

async function watchStatus() {
  try {
    const latest = await api('/api/status');
    if (latest.error && latest.error !== status.error) feedback(latest.error, true);
    const activeOrJustStopped = latest.phase !== 'stopped' || status.phase !== 'stopped';
    status = latest;
    if (status.phone !== 'ready') currentFrame = undefined;
    online = true;
    if (!setup || (activeOrJustStopped && !dirty && !busy && Date.now() - lastQueueSync > 3000)) {
      renderSetup(await api('/api/setup'));
      lastQueueSync = Date.now();
    }
  } catch {
    online = false;
    currentFrame = undefined;
  } finally {
    renderStatus();
    setTimeout(watchStatus, 900);
  }
}

async function paint(buffer) {
  if (drawing || buffer.byteLength <= 8) return;
  drawing = true;
  try {
    const header = new DataView(buffer);
    const geometry = header.getUint32(0);
    const width = header.getUint16(4);
    const height = header.getUint16(6);
    const bitmap = await createImageBitmap(new Blob([buffer.slice(8)], {type: 'image/jpeg'}));
    if (ui.screen.width !== width) ui.screen.width = width;
    if (ui.screen.height !== height) ui.screen.height = height;
    ui.screen.getContext('2d').drawImage(bitmap, 0, 0);
    bitmap.close();
    if (pointer && pointer.geometry !== geometry) endPointer();
    currentFrame = {geometry, width, height};
    renderStatus();
  } finally {
    drawing = false;
  }
}

function connectVideo() {
  socket = new WebSocket(`ws://${location.host}/ws`);
  socket.binaryType = 'arraybuffer';
  socket.addEventListener('message', event => {
    if (event.data instanceof ArrayBuffer) paint(event.data).catch(() => {});
  });
  socket.addEventListener('close', () => {
    endPointer();
    currentFrame = undefined;
    renderStatus();
    setTimeout(connectVideo, 1500);
  });
}

function getPoint(event, clamp) {
  const {geometry, width, height} = currentFrame;
  const rect = ui.viewport.getBoundingClientRect();
  const scale = Math.min(rect.width / width, rect.height / height);
  const x = (event.clientX - rect.left - (rect.width - width * scale) / 2) / (width * scale);
  const y = (event.clientY - rect.top - (rect.height - height * scale) / 2) / (height * scale);
  if (!clamp && (x < 0 || x > 1 || y < 0 || y > 1)) return;
  return {geometry, x: Math.min(1, Math.max(0, x)), y: Math.min(1, Math.max(0, y))};
}

function sendTouch(action, point) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({action, ...point}));
}

function endPointer(event) {
  if (!pointer || (event && event.pointerId !== pointer.id)) return;
  const point = pointer.point;
  const id = pointer.id;
  pointer = undefined;
  sendTouch('up', point);
  if (ui.viewport.hasPointerCapture(id)) ui.viewport.releasePointerCapture(id);
}

ui.viewport.addEventListener('pointerdown', event => {
  if (!currentFrame || !status.control || !online || pointer || event.button !== 0) return;
  const point = getPoint(event, false);
  if (!point) return;
  event.preventDefault();
  pointer = {id: event.pointerId, geometry: point.geometry, point, scheduled: false};
  ui.viewport.setPointerCapture(event.pointerId);
  sendTouch('down', point);
});
ui.viewport.addEventListener('pointermove', event => {
  if (!pointer || pointer.id !== event.pointerId || !currentFrame) return;
  const current = pointer;
  current.point = getPoint(event, true);
  if (!current.scheduled) {
    current.scheduled = true;
    requestAnimationFrame(() => {
      current.scheduled = false;
      if (pointer === current) sendTouch('move', current.point);
    });
  }
});
for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) ui.viewport.addEventListener(type, endPointer);
window.addEventListener('blur', () => endPointer());

watchStatus();
connectVideo();

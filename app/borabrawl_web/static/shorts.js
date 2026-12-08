const phases = {
  connect: 'Canal a conectar', disabled: 'Desativado', waiting: 'Aguardando live',
  collecting: 'Procurando lances', rendering: 'Montando Short', uploading: 'Enviando',
  deferred: 'Aguardando a live', editorial: 'Boletim com prioridade', quota: 'Limite atingido',
  stopped: 'Parado', error: 'Atenção',
};
const privacy = {public: 'Público', unlisted: 'Não listado', private: 'Privado'};
const timestamp = new Intl.DateTimeFormat('pt-BR', {
  dateStyle: 'short', timeStyle: 'short', timeZone: 'America/Sao_Paulo',
});

export function shortsPanel(ui, api, node, displayMetrics, indicator) {
  const settings = ui['shorts-settings'];
  const fields = settings.elements;
  const channelNote = ui['shorts-channel-note'];
  let state;
  let busy = false;
  let dirty = false;
  let next = 0;
  let refreshing = false;

  const message = (target, text, error = false) => {
    indicator(target, text, error ? 'bad' : 'muted');
  };
  const channelLabel = channel => [channel.title, channel.handle, channel.id].filter(Boolean).join(' · ');

  function fill(values) {
    for (const name of ['live_url', 'daily_limit', 'min_seconds', 'max_seconds', 'visibility',
      'model', 'title_pattern', 'description_pattern']) fields[name].value = values[name];
    fields.audience.value = values.audience === null ? '' : String(values.audience);
    fields.notify_subscribers.checked = values.notify_subscribers;
    for (const field of fields.highlights) field.checked = values.highlights.includes(field.value);
  }

  function render() {
    if (!state) return;
    const values = state.settings;
    const worker = state.worker || {};
    const channel = state.channel;
    const shared = state.provider === 'boletim';
    const ready = !!channel && values.audience !== null && !dirty;
    const pending = state.test?.pending && state.test.expires * 1000 >= Date.now();
    const testLabel = pending ? 'Teste armado. Aguardando um lance da live.' :
      state.tested ? 'Teste privado confirmado pelo YouTube.' : 'Envie um teste privado antes de ativar.';
    ui['shorts-headline'].textContent = values.enabled ? 'Publicação automática · ' + privacy[values.visibility] :
      channel ? 'Publicação automática desativada' : 'Conecte o canal de Brawl para começar.';
    ui['shorts-channel'].textContent = channel ? channelLabel(channel) : 'Canal do YouTube a conectar.';
    ui['shorts-oauth-details'].hidden = shared;
    ui['shorts-shared-oauth'].hidden = !shared;
    ui['shorts-connect'].disabled = busy || !state.client_configured;
    ui['shorts-disconnect'].hidden = !channel;
    ui['shorts-disconnect'].textContent = shared ? 'Desconectar do painel' : 'Desconectar';
    ui['shorts-disconnect'].disabled = busy;
    ui['shorts-save'].disabled = busy || !dirty;
    ui['shorts-candidate'].hidden = !state.candidate;
    ui['shorts-candidate-label'].textContent = state.candidate ? channelLabel(state.candidate) : '';
    ui['shorts-confirm'].disabled = busy;
    ui['shorts-test'].disabled = busy || !ready || pending || values.enabled;
    ui['shorts-test-status'].textContent = dirty ? 'Salve a configuração antes de publicar.' : testLabel;
    ui['shorts-authorize-label'].hidden = !ready || !state.tested || values.enabled;
    ui['shorts-activate'].hidden = values.enabled;
    ui['shorts-activate'].disabled = busy || !ready || !state.tested || !ui['shorts-authorize'].checked;
    ui['shorts-pause'].hidden = !values.enabled && !pending;
    ui['shorts-pause'].textContent = values.enabled ? 'Pausar publicações' : 'Cancelar teste';
    ui['shorts-pause'].disabled = busy;
    ui['shorts-key-status'].textContent = state.key_configured ? 'Chave salva no Ubuntu.' : 'Chave a configurar.';
    ui['shorts-active-source'].hidden = !worker.source;
    if (worker.source) ui['shorts-active-source'].href = worker.source;
    ui['shorts-worker-note'].textContent = worker.reason || '';
    const model = {local: 'IA local', template: 'Modelo de texto'}[worker.model] || 'Aguardando corte';
    displayMetrics(ui['shorts-metrics'], [
      ['Estado', phases[worker.phase] || 'Aguardando'],
      ['Envios hoje', state.today + ' / ' + values.daily_limit],
      ['Na fila', worker.queued ?? 0], ['Textos', model],
    ]);
    const list = ui['shorts-recent-rows'];
    list.hidden = !state.recent.length;
    ui['shorts-recent-empty'].hidden = !list.hidden;
    list.replaceChildren(...state.recent.map(item => {
      const entry = node('li');
      const link = node('a', item.title);
      link.href = 'https://www.youtube.com/shorts/' + encodeURIComponent(item.video);
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      entry.append(link, node('span', (item.test ? 'Teste privado' : privacy[item.visibility]) + ' · ' +
        timestamp.format(new Date(item.updated * 1000)), 'muted'));
      return entry;
    }));
  }

  function apply(data, fillForm = false) {
    if (!state || fillForm) {
      fill(data.settings);
      dirty = false;
    }
    state = data;
    render();
  }

  async function refresh(force = false) {
    if (busy || refreshing || !force && Date.now() < next) return;
    refreshing = true;
    next = Date.now() + 3000;
    try {
      const data = await api('/api/shorts');
      if (!busy) apply(data);
      if (state?.oauth_note && !channelNote.textContent) message(channelNote, state.oauth_note, true);
    } catch (error) {
      message(ui['shorts-worker-note'], error.message, true);
    } finally {
      refreshing = false;
    }
  }

  async function action(target, call, success = '') {
    if (busy) return;
    busy = true;
    message(target, 'Aguarde…');
    render();
    try {
      await call();
      message(target, success);
    } catch (error) {
      message(target, error.message, true);
    } finally {
      busy = false;
      render();
    }
  }

  settings.addEventListener('input', () => {
    dirty = true;
    ui['shorts-authorize'].checked = false;
    message(ui['shorts-settings-note'], '');
    render();
  });
  settings.addEventListener('submit', event => {
    event.preventDefault();
    const values = Object.fromEntries(new FormData(settings));
    values.highlights = new FormData(settings).getAll('highlights');
    values.audience = values.audience === '' ? null : values.audience === 'true';
    values.notify_subscribers = fields.notify_subscribers.checked;
    for (const key of ['daily_limit', 'min_seconds', 'max_seconds']) values[key] = Number(values[key]);
    action(ui['shorts-settings-note'], async () => apply(await api('/api/shorts', 'PUT', values), true), 'Configuração salva.');
  });
  ui['shorts-client-form'].addEventListener('submit', event => {
    event.preventDefault();
    action(channelNote, async () => {
      const fileInput = ui['shorts-client-file'];
      const file = fileInput.files[0];
      if (!file || file.size > 16000) throw new Error('Selecione o JSON do cliente OAuth para computador.');
      let client;
      try { client = JSON.parse(await file.text()); }
      catch { throw new Error('O arquivo selecionado contém um JSON inválido.'); }
      apply(await api('/api/shorts/client', 'POST', {client}));
      fileInput.value = '';
    }, 'Cliente OAuth configurado.');
  });
  ui['shorts-connect'].addEventListener('click', () => action(channelNote, async () => {
    const grant = await api('/api/shorts/connect', 'POST');
    window.location.assign(grant.url);
  }));
  ui['shorts-confirm'].addEventListener('click', () => action(channelNote, async () => {
    apply(await api('/api/shorts/confirm', 'POST', {channel: state.candidate.id}));
    ui['shorts-authorize'].checked = false;
  }, 'Canal confirmado.'));
  ui['shorts-disconnect'].addEventListener('click', () => {
    const text = state.provider === 'boletim' ? 'Remover deste painel a autorização do canal de Brawl?' :
      'Desconectar o canal e revogar o acesso do BoraBrawl ao YouTube?';
    if (!window.confirm(text)) return;
    action(channelNote, async () => apply(await api('/api/shorts/disconnect', 'POST')), 'Canal desconectado.');
  });
  ui['shorts-test'].addEventListener('click', () => action(channelNote, async () => {
    apply(await api('/api/shorts/test', 'POST'));
  }, 'O próximo corte elegível será enviado como privado.'));
  ui['shorts-authorize'].addEventListener('input', render);
  ui['shorts-activate'].addEventListener('click', () => action(channelNote, async () => {
    apply(await api('/api/shorts/activate', 'POST', {channel: state.channel.id, confirmed: ui['shorts-authorize'].checked}));
    ui['shorts-authorize'].checked = false;
  }, 'Publicação automática ativada.'));
  ui['shorts-pause'].addEventListener('click', () => action(channelNote, async () => {
    apply(await api('/api/shorts/pause', 'POST'));
    ui['shorts-authorize'].checked = false;
  }, 'Envios pausados.'));
  ui['shorts-key-form'].addEventListener('submit', event => {
    event.preventDefault();
    const input = ui['shorts-live-key'];
    const key = input.value;
    input.value = '';
    action(ui['shorts-key-note'], async () => apply(await api('/api/shorts/live-key', 'POST', {key})),
      'Chave salva para a próxima live.');
  });

  const telegramNote = ui['telegram-feedback'];
  let telegramBusy = false;
  let nextTelegram = 0;

  function showTelegram(data) {
    const waiting = ['checking', 'pending'].includes(data.phase);
    ui['telegram-pair'].disabled = waiting;
    ui['telegram-test'].disabled = !data.paired;
    ui['telegram-code'].hidden = data.phase !== 'pending';
    if (data.phase === 'pending') {
      ui['telegram-chat'].href = 'https://t.me/' + encodeURIComponent(data.username);
      ui['telegram-chat'].textContent = '@' + data.username;
      ui['telegram-command'].textContent = '/start ' + data.code;
    }
    const labels = {checking: 'Consultando o Telegram…', pending: 'Aguardando o código no chat.',
      paired: 'Telegram pareado.'};
    message(telegramNote, data.message || labels[data.phase] || (data.paired ? 'Telegram pareado.' : ''),
      data.phase === 'error');
  }

  async function telegramCall(path, method, body) {
    if (telegramBusy) return;
    telegramBusy = true;
    let pending = false;
    try {
      const data = await api(path, method, body);
      showTelegram(data);
      pending = ['checking', 'pending'].includes(data.phase);
    }
    catch (error) { message(telegramNote, error.message, true); }
    finally {
      telegramBusy = false;
      nextTelegram = Date.now() + (pending ? 750 : method === 'POST' ? 5000 : 2500);
    }
  }

  function telegramPoll(force = false) {
    if (ui['telegram-details'].open && (force || Date.now() >= nextTelegram)) {
      telegramCall('/api/telegram', 'GET');
    }
  }

  ui['telegram-details'].addEventListener('toggle', () => telegramPoll(true));
  ui['telegram-form'].addEventListener('submit', event => {
    event.preventDefault();
    if (telegramBusy) return;
    const input = ui['telegram-token'];
    const token = input.value;
    input.value = '';
    telegramCall('/api/telegram/pair', 'POST', {token});
  });
  ui['telegram-test'].addEventListener('click', () => telegramCall('/api/telegram/test', 'POST'));

  return {refresh, telegramPoll};
}

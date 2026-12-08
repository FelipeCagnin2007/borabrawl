const colors = ['#6929bb', '#1854bd', '#28702f', '#96470d'];
const dash = [[], [7, 3], [2, 3], [10, 3, 2, 3]];

export function trophyPanel(ui, api, node, icon, value, signed) {
  let selected;
  let snapshot;
  let busy = false;
  let request = 0;
  let refreshed = 0;
  let rendered = '';
  const chart = ui['trophy-chart'];
  const plot = ui['trophy-plot'];
  const tooltip = ui['trophy-tooltip'];
  const hiddenSeries = new Set();
  const date = new Intl.DateTimeFormat('pt-BR', {day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit'});
  const axisDay = new Intl.DateTimeFormat('pt-BR', {day: '2-digit', month: '2-digit'});
  const axisHour = new Intl.DateTimeFormat('pt-BR', {hour: '2-digit', minute: '2-digit'});
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  let cursor = null;
  let geometry;
  let nextX;
  let pendingPointer = 0;
  const period = ui['trophy-period'];

  function draw() {
    if (!snapshot || plot.hidden || ui.trophies.hidden) return;
    const plotted = snapshot.series.filter(series => series.points.length);
    const lines = plotted.filter(series => !hiddenSeries.has(series.id));
    const width = chart.clientWidth;
    const height = chart.clientHeight;
    if (width === 0 || height === 0) return;
    const scale = Math.min(2, window.devicePixelRatio || 1);
    chart.width = Math.round(width * scale);
    chart.height = Math.round(height * scale);
    const ctx = chart.getContext('2d');
    ctx.scale(scale, scale);
    if (!lines.length) {
      geometry = undefined;
      tooltip.hidden = true;
      ctx.fillStyle = '#615b73';
      ctx.font = '13px system-ui';
      ctx.textAlign = 'center';
      ctx.fillText('Ative uma série na legenda para ver os saldos.', width / 2, height / 2);
      return;
    }

    const values = lines.flatMap(line => line.points);
    const range = Math.max(1, ...values) - Math.min(0, ...values);
    const order = 10 ** Math.floor(Math.log10(range / 4));
    const step = Math.max(1, ([1, 2, 2.5, 5, 10].find(n => n * order >= range / 4) || 10) * order);
    const min = Math.floor(Math.min(0, ...values) / step) * step;
    const max = Math.ceil(Math.max(1, ...values) / step) * step;
    const left = Math.max(47, Math.max(signed(min).length, signed(max).length) * 8);
    const right = width - 15;
    const bottom = height - 29;
    const top = 15;
    const length = lines[0].points.length;
    const x = i => left + (right - left) * i / (length - 1);
    const y = v => bottom - (v - min) / (max - min) * (bottom - top);
    geometry = {left, right, length};
    const dateAt = i => new Date((snapshot.start + snapshot.step * i) * 1000);
    const axisDate = snapshot.period === '24h' ? axisHour : axisDay;
    ctx.font = '11px system-ui';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let tick = min; tick <= max + step / 100; tick += step) {
      ctx.strokeStyle = Math.abs(tick) < step / 100 ? '#9289a3' : '#e9e4ef';
      ctx.beginPath();
      ctx.moveTo(left, y(tick));
      ctx.lineTo(right, y(tick));
      ctx.stroke();
      ctx.fillStyle = '#615b73';
      ctx.fillText(signed(Number(tick.toFixed(2))), left - 7, y(tick));
    }
    const axisIndices = width >= 510 ? [0, .25, .5, .75, 1] : [0, .5, 1];
    for (const fraction of axisIndices) {
      const index = Math.round((length - 1) * fraction);
      ctx.textAlign = fraction === 0 ? 'left' : fraction === 1 ? 'right' : 'center';
      ctx.fillText(axisDate.format(dateAt(index)), x(index), height - 12);
    }

    const path = line => {
      ctx.beginPath();
      ctx.moveTo(x(0), y(line.points[0]));
      line.points.slice(1).forEach((point, i) => ctx.lineTo(x(i + 1), y(point)));
    };
    if (lines.length === 1) {
      path(lines[0]);
      ctx.lineTo(x(length - 1), y(0));
      ctx.lineTo(x(0), y(0));
      ctx.closePath();
      ctx.fillStyle = colors[snapshot.series.indexOf(lines[0])] + '21';
      ctx.fill();
    }
    for (const line of lines) {
      const index = snapshot.series.indexOf(line);
      ctx.strokeStyle = colors[index];
      ctx.lineWidth = 2.2;
      ctx.lineJoin = 'round';
      ctx.setLineDash(dash[index]);
      path(line);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    if (cursor === null || cursor >= length) return;
    const anchor = x(cursor);
    ctx.strokeStyle = '#887990';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(anchor, top);
    ctx.lineTo(anchor, bottom);
    ctx.stroke();
    for (const line of lines) {
      ctx.fillStyle = colors[snapshot.series.indexOf(line)];
      ctx.beginPath();
      ctx.arc(anchor, y(line.points[cursor]), 4, 0, 2 * Math.PI);
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
    }

    const label = date.format(dateAt(cursor));
    tooltip.replaceChildren(node('strong', label), ...lines.map(line => {
      const item = node('div');
      item.append(node('span', line.name), node('b', signed(line.points[cursor])));
      return item;
    }));
    tooltip.hidden = false;
    const gap = 10;
    const proposed = anchor + gap + tooltip.offsetWidth < width ? anchor + gap : anchor - tooltip.offsetWidth - gap;
    tooltip.style.left = Math.max(6, Math.min(width - tooltip.offsetWidth - 6, proposed)) + 'px';
  }

  function clearPoint() {
    cursor = null;
    tooltip.hidden = true;
    draw();
  }

  chart.addEventListener('pointermove', event => {
    if (!geometry || event.pointerType === 'touch') return;
    nextX = event.offsetX;
    if (pendingPointer) return;
    pendingPointer = requestAnimationFrame(() => {
      pendingPointer = 0;
      if (geometry) pointAt(nextX);
    });
  });

  function pointAt(x) {
    if (!geometry) return;
    const {left, right, length} = geometry;
    const index = Math.max(0, Math.min(length - 1, Math.round((x - left) / (right - left) * (length - 1))));
    if (index !== cursor) {
      cursor = index;
      draw();
    }
  }
  chart.addEventListener('pointerdown', event => pointAt(event.offsetX));
  chart.addEventListener('pointerleave', () => {
    cancelAnimationFrame(pendingPointer);
    pendingPointer = 0;
    clearPoint();
  });
  chart.addEventListener('blur', clearPoint);
  chart.addEventListener('keydown', event => {
    if (!geometry || !['ArrowLeft', 'ArrowRight', 'Home', 'End', 'Escape'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === 'Escape') {
      clearPoint();
      return;
    }
    const last = geometry.length - 1;
    const target = event.key === 'Home' ? 0 : event.key === 'End' ? last
      : Math.max(0, Math.min(last, (cursor ?? last) + (event.key === 'ArrowRight' ? 1 : -1)));
    cursor = target;
    draw();
    ui['trophy-point'].textContent = [...tooltip.children].map(child =>
      [...child.children].map(part => part.textContent).join(' ') || child.textContent).join('. ');
  });

  function render(data) {
    const key = JSON.stringify([data.period, data.brawlers, data.series]);
    if (key === rendered) return;
    rendered = key;
    const periodChanged = snapshot && snapshot.period !== data.period;
    snapshot = data;
    if (periodChanged) {
      cursor = null;
      tooltip.hidden = true;
    }
    const accountNames = data.brawlers;
    if (selected) selected = selected.filter(id => accountNames.some(row => row.id === id));
    const active = selected || data.series.map(row => row.id);
    const max = Math.max(1, ...accountNames.map(row => row.trophies ?? 0));
    const list = ui['trophy-rows'];
    const focused = document.activeElement?.dataset.trophyBrawler;
    const fragment = document.createDocumentFragment();
    for (const row of accountNames) {
      const item = node('li');
      const button = node('button', '', 'trophy-row');
      button.type = 'button';
      button.dataset.trophyBrawler = row.id;
      button.setAttribute('aria-pressed', String(active.includes(row.id)));
      const main = node('span');
      main.append(node('span', row.name, 'trophy-row-name'));
      if (row.prestige >= 1) main.append(node('span', 'Prestígio ' + row.prestige, 'trophy-row-note'));
      if (row.trophies !== null) {
        const bar = node('span', '', 'trophy-bar');
        bar.style.setProperty('--bar', 100 * row.trophies / max + '%');
        bar.setAttribute('aria-hidden', 'true');
        main.append(bar);
      }
      const score = node('span', row.trophies === null ? 'Sem leitura' : value(row.trophies), 'trophy-row-score');
      if (row.trophies !== null) score.title = row.observed_at
        ? 'Leitura de ' + new Date(row.observed_at * 1000).toLocaleString('pt-BR') : 'Último valor salvo';
      button.append(icon('brawlers', row.id), main, score);
      item.append(button);
      fragment.append(item);
    }
    list.replaceChildren(fragment);
    if (focused) [...list.querySelectorAll('button')].find(button => button.dataset.trophyBrawler === focused)?.focus({preventScroll: true});
    ui['trophy-coverage'].textContent = accountNames.length ? value(accountNames.length, ' brawlers') : '';
    ui['trophy-empty'].textContent = !accountNames.length ? 'Aguardando o elenco verificado da conta.'
      : !data.series.some(row => row.matches) ? 'Nenhuma partida com troféus confirmados nessa seleção.' : '';
    plot.hidden = !data.series.some(row => row.matches);
    ui['trophy-legend'].replaceChildren(...data.series.map((line, index) => {
      const item = node('li');
      const button = node('button', '', 'legend-item');
      button.type = 'button';
      const marker = node('span', '', 'series-key');
      marker.style.setProperty('--series-color', colors[index]);
      marker.style.borderTopStyle = index === 0 ? 'solid' : index === 2 ? 'dotted' : 'dashed';
      marker.setAttribute('aria-hidden', 'true');
      button.append(marker, node('span', line.name),
        node('span', line.matches ? signed(line.points.at(-1)) + ' · ' + value(line.matches, ' partidas')
          : 'Sem partidas confirmadas', 'legend-result'));
      button.setAttribute('aria-pressed', String(!hiddenSeries.has(line.id)));
      button.disabled = !line.matches;
      button.addEventListener('click', () => {
        if (hiddenSeries.has(line.id)) hiddenSeries.delete(line.id);
        else hiddenSeries.add(line.id);
        button.setAttribute('aria-pressed', String(!hiddenSeries.has(line.id)));
        clearPoint();
      });
      item.append(button);
      return item;
    }));
    draw();
    if (periodChanged && !plot.hidden && !reduceMotion.matches) plot.animate([{opacity: .65}, {opacity: 1}], 160);
  }

  function feedback(message) {
    ui['trophy-error'].hidden = !message;
    ui['trophy-error'].textContent = message;
  }

  async function refresh(force = false) {
    if (ui.trophies.hidden || !force && (busy || Date.now() - refreshed < 15000)) return;
    const id = ++request;
    busy = true;
    ui['trophy-grid'].setAttribute('aria-busy', 'true');
    try {
      const query = new URLSearchParams({period: period.value});
      if (selected) for (const brawler of selected.length ? selected : ['']) query.append('brawler', brawler);
      const data = await api('/api/trophies?' + query);
      if (id !== request || ui.trophies.hidden) return;
      refreshed = Date.now();
      feedback('');
      render(data);
    } catch (error) {
      if (id === request && !ui.trophies.hidden) feedback(error.message);
    } finally {
      if (id === request) {
        busy = false;
        ui['trophy-grid'].setAttribute('aria-busy', 'false');
      }
    }
  }

  ui['trophy-rows'].addEventListener('click', event => {
    const id = event.target.closest('[data-trophy-brawler]')?.dataset.trophyBrawler;
    if (!id || !snapshot) return;
    const active = selected || snapshot.series.map(row => row.id);
    if (active.length >= 4 && !active.includes(id)) {
      feedback('Remova um brawler da comparação para adicionar outro.');
      return;
    }
    selected = active.includes(id) ? active.filter(name => name !== id) : [...active, id];
    refresh(true);
  });
  period.addEventListener('change', () => refresh(true));
  new ResizeObserver(draw).observe(chart);
  return {refresh, draw};
}

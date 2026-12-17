'use strict';
// All interactions run locally; no external API or build step is required.
(function () {
  const D = window.MMC_DATA;
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const fmt = (v, d = 3) => v.toFixed(d);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  function setPressed(group, button) {
    $$('button', group).forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
  }

  /* Domain distribution */
  const domainMax = Math.max(...D.domains.map((d) => d[1]));
  $('#domain-bars').innerHTML = D.domains.map(([name, count, kind]) => `
    <div class="domain-row"><span class="domain-name">${esc(name)}</span>
      <span class="domain-track"><span class="domain-fill ${kind}" style="width:${(count / domainMax) * 100}%"></span></span>
      <span class="domain-count">${count}</span></div>`).join('');

  /* Swap test */
  const swap = { fwd: 'A', rev: 'A' };
  const mirror = { A: 'B', B: 'A', Tie: 'Tie' };
  function renderSwap() {
    const cf = swap.fwd === 'A' ? 1 : 0;
    const cr = swap.rev === 'B' ? 1 : 0;
    const guess = swap.fwd !== mirror[swap.rev];
    $('#swap-acc').textContent = String((cf + cr) / 2);
    $('#swap-sym').textContent = String(cf * cr);
    $('#swap-vg').textContent = guess ? 'Yes' : 'No';
    $('#swap-vg').className = guess ? 'bad' : 'good';
    let msg;
    if (cf && cr) msg = 'Order-robust and correct: full credit on every metric.';
    else if (!guess) msg = 'Consistent but wrong: no verdict guess, yet no accuracy credit either.';
    else if (swap.fwd === swap.rev && swap.fwd !== 'Tie') msg = `Position bias: the judge always picks the ${swap.fwd === 'A' ? 'first' : 'second'} response. ${cf || cr ? 'It earns half the Acc credit, but no symmetric credit.' : ''}`;
    else msg = cf || cr ? 'Correct in only one order: half the Acc credit, no Acc_sym credit, and a verdict guess.' : 'Inconsistent and wrong in both orders.';
    $('#swap-message').textContent = msg;
  }
  $$('.segmented').forEach((group) => group.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    swap[group.dataset.order] = b.dataset.value;
    setPressed(group, b);
    renderSwap();
  }));
  renderSwap();

  /* Leaderboard */
  const state = { sort: 'acc', dir: -1, filter: 'all', domains: false };
  const filters = {
    all: () => true,
    judge: (r) => r.group === 'judge',
    qwen: (r) => r.group === 'qwen-t' || r.group === 'qwen-i',
    compass: (r) => r.group === 'compass' || (r.group === 'qwen-i' && /35B|122B/.test(r.name))
  };
  const metricCols = [['acc', 'Acc ↑'], ['sym', 'Acc<sub>sym</sub> ↑'], ['vg', 'VG ↓']];
  const best = { acc: Math.max(...D.leaderboard.map((r) => r.acc)), sym: Math.max(...D.leaderboard.map((r) => r.sym)), vg: Math.min(...D.leaderboard.map((r) => r.vg)) };
  const lowerBetter = (key) => key === 'vg' || key === 'gap';
  const value = (r, key) => (key.startsWith('d') ? r.domains[Number(key.slice(1))] : key === 'gap' ? r.acc - r.sym : r[key]);

  function headerButton(key, label) {
    const active = state.sort === key;
    // state.dir === -1 means "best first"; translate to the real numeric direction.
    const descending = (state.dir === -1) !== lowerBetter(key);
    const aria = active ? (descending ? 'descending' : 'ascending') : 'none';
    return `<th scope="col" aria-sort="${aria}" class="num${key.startsWith('d') ? ' domain-col' : ''}"><button type="button" data-sort="${key}">${label}<span class="sort-icon" aria-hidden="true">${active ? (descending ? '▼' : '▲') : '↕'}</span></button></th>`;
  }

  function renderBoard() {
    const table = $('#leaderboard');
    table.classList.toggle('with-domains', state.domains);
    const domainHeads = state.domains ? D.domainNames.map((n, i) => headerButton(`d${i}`, n)).join('') : '';
    $('thead', table).innerHTML = `<tr><th scope="col" class="rank">#</th><th scope="col">Model</th>${domainHeads}${metricCols.map(([k, l]) => headerButton(k, l)).join('')}${headerButton('gap', 'Acc − Acc<sub>sym</sub>')}</tr>`;
    const lower = lowerBetter(state.sort);
    const rows = D.leaderboard.filter(filters[state.filter]).slice().sort((a, b) => {
      const bestFirst = lower ? value(a, state.sort) - value(b, state.sort) : value(b, state.sort) - value(a, state.sort);
      return state.dir === -1 ? bestFirst : -bestFirst;
    });
    $('tbody', table).innerHTML = rows.map((r, i) => {
      const gap = r.acc - r.sym;
      const tag = r.group === 'compass' ? '<span class="tag tag-ours">Ours</span>' : r.group === 'qwen-t' ? '<span class="tag">Thinking</span>' : r.group === 'qwen-i' ? '<span class="tag tag-muted">Instruct</span>' : '';
      const domainCells = state.domains ? r.domains.map((v) => `<td class="num domain-col">${fmt(v)}</td>`).join('') : '';
      const cell = (k) => `<td class="num${r[k] === best[k] ? ' best' : ''}">${fmt(r[k])}</td>`;
      return `<tr class="${r.group === 'compass' ? 'ours-row' : ''}"><td class="rank">${i + 1}</td><th scope="row">${esc(r.name)}${tag}</th>${domainCells}${cell('acc')}${cell('sym')}${cell('vg')}
        <td class="num"><span class="gap-cell"><span class="gap-bar"><span style="width:${Math.min(gap / 0.45, 1) * 100}%" class="${gap > 0.2 ? 'gap-high' : ''}"></span></span><span>${fmt(gap)}</span></span></td></tr>`;
    }).join('');
  }
  // First click on any column sorts best-first; a second click reverses it.
  $('#leaderboard').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-sort]');
    if (!b) return;
    const key = b.dataset.sort;
    if (state.sort === key) state.dir *= -1; else { state.sort = key; state.dir = -1; }
    renderBoard();
    const again = $(`button[data-sort="${key}"]`);
    if (again) again.focus();
  });
  $('.table-toolbar .filter-group').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-filter]');
    if (!b) return;
    state.filter = b.dataset.filter;
    setPressed(e.currentTarget, b);
    renderBoard();
  });
  $('#domain-toggle').addEventListener('change', (e) => { state.domains = e.target.checked; renderBoard(); });
  renderBoard();

  /* CompassRM gains */
  const gain = { scale: '122B', bench: 'mmc' };
  const metricMeta = [['Acc', 'up'], ['Acc<sub>sym</sub>', 'up'], ['VG', 'down']];
  function renderGains() {
    const g = D.gains[gain.scale];
    const [base, ours] = g[gain.bench];
    $('#gain-bars').innerHTML = metricMeta.map(([label, dir], i) => {
      const delta = ours[i] - base[i];
      const good = dir === 'up' ? delta > 0 : delta < 0;
      return `<div class="gain-metric"><div class="gain-label"><strong>${label}</strong><span>${dir === 'up' ? 'higher is better' : 'lower is better'}</span></div>
        <div class="gain-pair">
          <div class="gain-line"><span class="gain-name">${esc(g.base)}</span><span class="gain-track"><span class="gain-fill base" style="width:${base[i] * 100}%"></span></span><span class="gain-val">${fmt(base[i], 4)}</span></div>
          <div class="gain-line"><span class="gain-name ours-name">${esc(g.model)}</span><span class="gain-track"><span class="gain-fill ours" style="width:${ours[i] * 100}%"></span></span><span class="gain-val">${fmt(ours[i], 4)}</span></div>
        </div><div class="gain-delta ${good ? 'good' : 'bad'}">${delta > 0 ? '↑' : '↓'} ${fmt(Math.abs(delta), 4)}</div></div>`;
    }).join('');
  }
  $$('.gain-controls .filter-group').forEach((group) => group.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.scale) gain.scale = b.dataset.scale;
    if (b.dataset.bench) gain.bench = b.dataset.bench;
    setPressed(group, b);
    renderGains();
  }));
  renderGains();

  /* Ablation */
  $('#ablation').innerHTML = `<div class="abl-row abl-head"><span>Setting</span><span>Acc ↑</span><span>Acc<sub>sym</sub> ↑</span><span>VG ↓</span></div>` +
    D.ablation.map(([name, acc, sym, vg], i) => `<div class="abl-row${i === D.ablation.length - 1 ? ' abl-final' : ''}"><span>${esc(name)}</span><span>${fmt(acc, 4)}</span><span>${fmt(sym, 4)}</span><span>${fmt(vg, 4)}</span></div>`).join('');

  /* Token efficiency */
  const tokMax = 3032;
  $('#tokens').innerHTML = D.tokens.map(([scale, items]) => `<div class="tok-group"><span class="tok-scale">${scale}</span>${items.map(([k, v]) => `
    <div class="tok-row"><span class="tok-name">${k}</span><span class="tok-track"><span class="tok-fill ${k === 'CompassRM' ? 'ours' : k === 'Thinking' ? 'think' : ''}" style="width:${Math.max((v / tokMax) * 100, 1.5)}%"></span></span><span class="tok-val">${v.toLocaleString('en-US')}</span></div>`).join('')}</div>`).join('');

  /* BibTeX copy */
  const copyBtn = $('#copy-bibtex');
  copyBtn.setAttribute('aria-live', 'polite');
  let copyReset;
  copyBtn.addEventListener('click', async () => {
    const bibtex = $('#bibtex');
    let copied = false;
    try {
      await navigator.clipboard.writeText(bibtex.textContent);
      copied = true;
    } catch {
      const range = document.createRange();
      range.selectNodeContents(bibtex);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      try {
        copied = document.execCommand('copy');
      } catch {
        // Keep the citation selected for manual copying.
      }
      if (copied) sel.removeAllRanges();
    }
    clearTimeout(copyReset);
    copyBtn.textContent = copied ? 'Copied' : 'Selected';
    copyBtn.title = copied ? '' : 'Copy the selected BibTeX with Ctrl+C, ⌘C or the Copy menu.';
    copyReset = setTimeout(() => {
      copyBtn.textContent = 'Copy';
      copyBtn.removeAttribute('title');
    }, copied ? 1800 : 5000);
  });

  /* Active nav link */
  const links = $$('.nav-links a');
  const sections = links.map((a) => $(a.getAttribute('href'))).filter(Boolean);
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) links.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === `#${en.target.id}`));
      });
    }, { rootMargin: '-40% 0px -55% 0px' });
    sections.forEach((s) => io.observe(s));
  }
})();

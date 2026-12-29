'use strict';

// Inspect one immutable comparison. Browsing the report never dispatches a job.
const Review = (() => {
  const labels = {
    inside: '范围内有店', outside: '超出上限', unlimited: '取消上限',
    triple: '同组三题全对', dev_match: '限距 · 有店', dev_none: '限距 · 无店',
    old: '原有选店任务', format: '格式与结束符'
  };
  const boundary = ['inside', 'outside', 'unlimited'];
  const isGroup = key => key === 'triple' || boundary.includes(key);
  const escape = value => String(value ?? '').replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const shortId = files => escape(files['adapters.safetensors'].slice(0, 10));
  let current;

  // Evaluate a group only if all three questions are correct; retain row identities
  // so that a user drilling down on one condition can still see its two controls.
  function indexGroups(rows) {
    const byId = new Map(rows.map(r => [r.uid, r]));
    return rows.filter(r => r.split === 'inside').map(r => {
      const suffix = r.uid.slice('inside'.length);
      return boundary.map(key => byId.get(key + suffix));
    });
  }

  function correct(r, side, format) {
    if (format) return r[side] != null && r[side + '_eos'];
    return r[side] === r.gold && r[side + '_eos'];
  }

  // Link a corrected rejection to any lost recommendations in that very scenario.
  const traded = ([inside, outside, unlimited]) =>
    outside.change === 'gained' && (inside.change === 'lost' || unlimited.change === 'lost');

  function samples(state) {
    const {key, groups, report} = state;
    const sets = isGroup(key) ? groups : report.rows
      .filter(r => r.split === key || key === 'format').map(r => [r]);
    const subset = {all: sets, lost: [], gained: [], fail: []};
    if (key === 'triple') {
      subset.trade = groups.filter(traded);
      subset.refused = [];
    }
    for (const set of sets) {
      const selected = boundary.includes(key) ? [set[boundary.indexOf(key)]] : set;
      const pass = side => selected.every(r => correct(r, side, key === 'format'));
      const before = pass('before'), after = pass('after');
      if (before && !after) subset.lost.push(set);
      if (!before && after) subset.gained.push(set);
      if (!after) subset.fail.push(set);
      if (subset.refused && set.every(r => r.after === 'N')) subset.refused.push(set);
    }
    return subset;
  }

  function selectSlice(state, key) {
    state.key = key;
    state.subset = samples(state);
    state.filter = state.subset.lost.length ? 'lost' : 'all';
    state.index = 0;
  }

  function scoreTable(name, keys, state) {
    const tally = (score, n, style) =>
      `<div class="rv-tally"><i aria-hidden="true" class="${style}" style="--portion:${100 * score / n}%"></i><b>${score}/${n}</b></div>`;
    const rows = keys.map(key => {
      const s = state.report.summary[key];
      const change = s.after - s.before;
      const button = `<button type="button" data-review-slice="${key}" aria-pressed="${state.key === key}" aria-label="查看${labels[key]}的逐题结果">${labels[key]}<span aria-hidden="true"> ›</span></button>`;
      return `<tr><th scope="row">${button}</th>
        <td>${tally(s.before, s.n, 'start')}</td><td>${tally(s.after, s.n, 'end')}</td>
        <td class="ok">${s.gained}</td><td class="danger">${s.lost}</td>
        <td class="${change > 0 ? 'ok' : change < 0 ? 'danger' : 'quiet'}"><b>${change > 0 ? '+' : ''}${change}</b></td></tr>`;
    }).join('');
    return `<table class="rv-score"><thead><tr><th scope="col">${name}</th>
      <th scope="col">起点</th><th scope="col">候选</th><th scope="col">改对</th>
      <th scope="col">改错</th><th scope="col">净增</th></tr></thead><tbody>${rows}</tbody></table>`;
  }

  function summary(state) {
    const {gate, manifest, summary: totals} = state.report;
    const {triple, format, outside} = totals;
    const trade = state.groups.filter(traded).length;
    const finding = outside.gained
      ? `<p>超出上限时，${outside.gained} 组从答错变成了正确拒绝。其中 ${trade} 组同时答错了至少一题原本会答的推荐题。</p>`
      : '';
    const failed = gate.checks.filter(([, ok]) => !ok);
    const message = gate.passed ? '本轮回归检查通过' : '有退步风险，暂缓发布';
    const list = checks => checks.map(([reason, ok]) =>
      `<li class="${ok ? 'ok' : 'danger'}"><b>${ok ? '通过' : '未通过'}</b>${escape(reason)}</li>`).join('');
    const warning = failed.length ? `<ul class="rv-rules">${list(failed)}</ul>` : '';
    const passed = gate.checks.filter(([, ok]) => ok);
    const checklist = passed.length ? `<details><summary>查看已通过的 ${passed.length} 项检查</summary><ul class="rv-rules">${list(passed)}</ul></details>` : '';
    return `<section class="card">
      <div class="bar"><h2>候选复评</h2><span class="cap ${gate.passed ? 'good' : 'bad'}">${message}</span></div>
      <p class="quiet">同一套 ${format.n} 道题，对比本轮训练起点 <code>${shortId(manifest.before)}</code> 与候选 <code>${shortId(manifest.after)}</code>。复评不会切换服务。</p>
      <div class="rv-verdict ${gate.passed ? 'rv-pass' : ''}">
        <h3>三题都答对的门店组　${triple.before}/${triple.n} → ${triple.after}/${triple.n}</h3>
        <p>每组先让门店在范围内，再移到上限外，最后取消距离限制。三次应依次推荐、拒绝、再推荐。</p>
        ${finding}
        ${warning}${checklist}
      </div>
      <div class="bar block"><h3>哪些题变好了，哪些变差了？</h3><small>点下方分组名称查看原题</small></div>
      ${scoreTable('距离对照', [...boundary, 'triple'], state)}
      ${scoreTable('回归检查', ['dev_match', 'dev_none', 'old', 'format'], state)}
      <small>“改错”表示起点答对、候选答错。“同组三题全对”按组计数，“格式与结束符”只检查输出格式和正常结束。开发题和合成题用于诊断，不能推断真实用户的准确率。</small>
    </section>`;
  }

  function condition(r) {
    if (!boundary.includes(r.split)) return escape(r.uid);
    const store = r.prompt.split('\n').find(line => line.startsWith(r.gold + ' '));
    const distance = store?.match(/(\d+)米\s*$/)?.[1];
    return labels[r.split] + (distance ? ' · ' + distance + ' 米' : '');
  }

  function answer(r, side, format) {
    const ok = correct(r, side, format);
    return `<td class="${ok ? 'ok' : 'danger'}"><b>${escape(r[side] ?? '异常')} ${ok ? '✓' : '×'}</b></td>`;
  }

  function rawOutput(r) {
    const raw = (side, title) => `<div><small>${title} · ${r[side + '_eos'] ? '正常结束' : '未正常结束'}</small><pre>${escape(r[side + '_raw'])}</pre></div>`;
    return `<article><b>${escape(r.uid)}</b><pre>${escape(r.prompt)}</pre>
      <div class="rv-raw">${raw('before', '起点')}${raw('after', '候选')}</div></article>`;
  }

  function example(state) {
    const {key, filter, subset, index} = state;
    const items = subset[filter];
    const set = items[index];
    const triple = isGroup(key), format = key === 'format';
    if (!set) return '<p>这个分组中暂无样本。</p>';
    const marker = triple ? '组号 ' + escape(set[0].uid.slice('inside-'.length)) : escape(set[0].uid);
    const nav = (delta, title) =>
      `<button type="button" class="sm" data-review-move="${delta}" ${items.length < 2 ? 'disabled' : ''}>${title}</button>`;
    const cases = set.map(r => `<tr class="${key === r.split && triple ? 'rv-selected' : ''}">
      <th scope="row">${condition(r)}</th><td>${escape(r.gold)}</td>
      ${answer(r, 'before', format)}${answer(r, 'after', format)}</tr>`).join('');
    const intro = triple
      ? `<p class="rv-prompt">${escape(set[0].prompt.split('\n').slice(0, 4).join('\n'))}</p>
         <small>上方是第一问。随后把目标门店移到 90 米，再保持 90 米并取消上限。</small>`
      : `<p class="rv-prompt">${escape(set[0].prompt)}</p>`;
    return `<div class="bar rv-pager">${nav(-1, triple ? '← 上一组' : '← 上一题')}
      <small aria-live="polite">${index + 1} / ${items.length}　${marker}</small>
      ${nav(1, triple ? '下一组 →' : '下一题 →')}</div>
      ${intro}
      <table class="rv-cases"><thead><tr><th scope="col">${triple ? '条件' : '题号'}</th><th scope="col">应答</th>
        <th scope="col">起点</th><th scope="col">候选</th></tr></thead><tbody>${cases}</tbody></table>
      <small>N 表示没有合适的门店。${format ? '对勾只表示格式正确且正常结束。' : '对勾表示答对，叉号表示答错。'}</small>
      <details><summary>查看完整输入与原始输出</summary>${set.map(rawOutput).join('')}</details>`;
  }

  function inspect(state) {
    const {key, subset, filter} = state;
    const names = {all: '全部', lost: '从对到错', gained: '从错到对', fail: '候选未通过',
      trade: '拒绝改对但推荐改错', refused: '三次均拒绝'};
    if (key === 'triple') Object.assign(names, {lost: '从全对到有错', gained: '从有错到全对'});
    const buttons = Object.keys(subset).map(k =>
      `<button type="button" class="sm" data-review-filter="${k}" aria-pressed="${filter === k}" ${subset[k].length ? '' : 'disabled'}>${names[k]} · ${subset[k].length}</button>`).join('');
    return `<div class="bar"><h2 tabindex="-1">逐题复查</h2><span class="cap">${labels[key]}</span></div>
      <div class="cluster rv-filters">${buttons}</div>
      <div data-review-example>${example(state)}</div>`;
  }

  function render(report) {
    const id = report.manifest.results_sha256;
    if (!current || current.id !== id) {
      current = {id, report, groups: indexGroups(report.rows)};
      selectSlice(current, 'triple');
    }
    current.report = report;
    const {manifest, gate} = report;
    const time = Number.isFinite(manifest.seconds) ? ' · ' + Number(manifest.seconds).toFixed(1) + ' 秒' : '';
    return `<div id="candidate-review" class="stack block" data-review-id="${escape(id)}">
      ${summary(current)}
      <section class="card" data-review-inspect>${inspect(current)}</section>
      <div class="card"><details><summary>版本与评测清单${time}</summary>
      <p>下方保留起点和候选的权重摘要、数据版本、解码参数、评分代码与结果摘要。检查规则为 ${escape(gate.version)}。</p>
      <pre>${escape(JSON.stringify(manifest, null, 2))}</pre></details></div>
    </div>`;
  }

  // Use dedicated buttons, leaving the workbench's own controls and navigation alone.
  document.addEventListener('click', event => {
    const button = event.target.closest('button');
    const root = button?.closest('#candidate-review');
    if (!root || button.disabled || !current || root.dataset.reviewId !== current.id) return;
    const {reviewSlice, reviewFilter, reviewMove} = button.dataset;
    const pane = root.querySelector('[data-review-inspect]');
    if (reviewSlice) {
      selectSlice(current, reviewSlice);
      root.querySelectorAll('[data-review-slice]').forEach(b => b.setAttribute('aria-pressed', b === button));
      pane.innerHTML = inspect(current);
      pane.querySelector('h2').focus({preventScroll:true});
      pane.scrollIntoView({block: 'nearest'});
    } else if (reviewFilter) {
      current.filter = reviewFilter;
      current.index = 0;
      pane.querySelectorAll('[data-review-filter]').forEach(b => b.setAttribute('aria-pressed', b === button));
      pane.querySelector('[data-review-example]').innerHTML = example(current);
    } else if (reviewMove) {
      const n = current.subset[current.filter].length;
      current.index = (current.index + Number(reviewMove) + n) % n;
      pane.querySelector('[data-review-example]').innerHTML = example(current);
      pane.querySelector(`[data-review-move="${reviewMove}"]`).focus({preventScroll:true});
    }
  });
  return {render};
})();

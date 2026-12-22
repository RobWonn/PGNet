'use strict';

const one = (selector, root = document) => root.querySelector(selector);
const all = (selector, root = document) => [...root.querySelectorAll(selector)];

function setupNavigation() {
  const menu = one('.menu');
  const links = all('nav a');
  const sections = links.map(link => one(link.hash));
  function toggle(open) {
    menu.setAttribute('aria-expanded', String(open));
    one('use', menu).setAttribute('href', open ? '#i-close' : '#i-menu');
  }
  menu.addEventListener('click', () => toggle(menu.getAttribute('aria-expanded') !== 'true'));
  document.addEventListener('click', event => {
    if (!menu.contains(event.target)) toggle(false);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
      toggle(false);
      menu.focus();
    }
  });
  one('.bar').addEventListener('focusout', event => {
    if (!one('.bar').contains(event.relatedTarget)) toggle(false);
  });

  function update() {
    const nearEnd = scrollY + innerHeight >= document.documentElement.scrollHeight - 4;
    const threshold = Math.max(94, innerHeight * .19);
    let active = -1;
    sections.forEach((section, i) => {
      if (nearEnd || section.getBoundingClientRect().top <= threshold) active = i;
    });
    links.forEach((link, i) => {
      if (active === i) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  window.addEventListener('scroll', update, {passive: true});
  window.addEventListener('resize', update);
  update();
}

function buttons(selector, onSelect) {
  const items = all(selector);
  for (const item of items) {
    item.addEventListener('click', () => {
      items.forEach(el => el.setAttribute('aria-pressed', String(item === el)));
      onSelect(item);
    });
  }
}

function setupExamples() {
  const gallery = one('#gallery');
  const list = all('[data-result]');
  const compare = one('#compare');
  const baseline = one('#baseline');
  const detail = one('#detail');
  // Center each crop on its original Figure 3 callout [translateX %, translateY %, scale].
  const callouts = {
    sofa: { partial: [57.22, 57.22, 2.372], xmfnet: [50.65, 68.52, 2.435], egiinet: [51.23, 61.95, 2.372], pgnet: [45.18, 62.88, 2.435], gt: [42.43, 64.6, 2.435] },
    chair: { partial: [-35.99, 35.21, 1.863], xmfnet: [-35.38, 40.86, 1.863], egiinet: [-35.34, 42.08, 1.863], pgnet: [-39.2, 44.67, 1.863], gt: [-35.69, 48.43, 1.912] },
    car: { partial: [54.07, 68.6, 2.292], xmfnet: [62.57, 62.03, 2.233], egiinet: [69.89, 63.26, 2.233], pgnet: [68.69, 49.83, 2.233], gt: [70.83, 54.4, 2.233] },
    lamp: { partial: [-35.99, 32.25, 1.531], xmfnet: [-27.43, 31.02, 1.531], egiinet: [-28.92, 33.31, 1.531], pgnet: [-32.26, 35.6, 1.531], gt: [-30.5, 35.3, 1.531] },
  };
  const narrow = matchMedia('(max-width: 710px)');
  let object = one('[data-object][aria-pressed="true"]');
  let pair = narrow.matches;
  const models = {
    partial: 'Partial input', xmfnet: 'XMFnet', egiinet: 'EGIInet',
    pgnet: 'PGNet (Ours)', gt: 'Ground truth',
  };

  function render() {
    const category = object.textContent;
    const focus = detail.getAttribute('aria-pressed') === 'true';
    gallery.classList.toggle('is-detail', focus);
    one('#example-caption').textContent = focus ? 'Details marked in Figure 3' : 'Four examples from Figure 3';
    list.forEach(link => {
      const key = link.dataset.result;
      const img = one('img', link);
      const path = 'media/examples/' + object.dataset.object + '-' + key + '.webp';
      const [dx, dy, factor] = callouts[object.dataset.object][key];
      img.style.setProperty('--detail', 'translate(' + dx + '%, ' + dy + '%) scale(' + factor + ')');
      link.hidden = pair && key !== 'pgnet' && key !== baseline.value;
      link.href = path;
      link.dataset.title = category + ' · ' + models[key];
      if (img.getAttribute('src') !== path) img.src = path;
      img.alt = category + ' point cloud · ' + models[key];
    });
    gallery.classList.toggle('is-pair', pair);
    compare.setAttribute('aria-pressed', String(pair));
    one('span', compare).textContent = pair ? 'All five' : 'Compare two';
    baseline.parentElement.hidden = !pair;
    one('#gallery-status').textContent = category + ' · ' +
      (pair ? models[baseline.value] + ' and PGNet' : 'All five views');
  }
  buttons('[data-object]', button => { object = button; render(); });
  compare.addEventListener('click', () => { pair = !pair; render(); });
  detail.addEventListener('click', () => {
    detail.setAttribute('aria-pressed', String(detail.getAttribute('aria-pressed') !== 'true'));
    render();
  });
  baseline.addEventListener('change', render);
  narrow.addEventListener('change', () => { pair = narrow.matches; render(); });
  render();

  // Warm the other rows when the gallery approaches the viewport.
  if (!('IntersectionObserver' in window)) return;
  const observer = new IntersectionObserver(entries => {
    if (!entries.some(item => item.isIntersecting)) return;
    observer.disconnect();
    for (const choice of all('[data-object]')) {
      if (choice === object) continue;
      for (const key of Object.keys(models)) {
        const img = new Image();
        img.fetchPriority = 'low';
        img.src = 'media/examples/' + choice.dataset.object + '-' + key + '.webp';
      }
    }
  }, {rootMargin: '350px'});
  observer.observe(gallery);
}

// Keep the figure labels and bar lengths tied to the paper tables, including trailing zeros.
function drawPlot(panel) {
  const plot = one('.plot', panel);
  const fields = all('thead th', panel).map(cell => cell.textContent);
  const rows = all('tbody tr', panel).map(tr => [...tr.cells].map(cell => cell.textContent));
  const add = (parent, tag, css, label = '') => {
    const el = document.createElement(tag);
    el.className = css;
    el.textContent = label;
    parent.append(el);
    return el;
  };
  if (panel.id === 'panel-ablation') {
    plot.classList.add('ablation');
    fields.forEach(name => add(plot, 'b', '', name));
    const maxCD = Math.max(...rows.map(row => +row[1]));
    rows.forEach(([name, cd, score], index) => {
      const full = index === rows.length - 1 ? ' full' : '';
      add(plot, 'span', 'variant' + full, name);
      add(plot, 'span', 'value' + full, cd).style.setProperty('--ratio', cd / maxCD);
      add(plot, 'span', 'value' + full, score).style.setProperty('--ratio', score);
    });
    return;
  }
  const entries = rows.slice(-2);
  const max = panel.id === 'panel-fscore' ? 1 : Math.max(...entries.flatMap(row => row.slice(2)));
  const legend = add(plot.parentElement, 'div', 'legend');
  plot.before(legend);
  for (const row of entries) add(legend, 'span', '', row[0].replace(' (Ours)', ''));
  plot.classList.add('bars');
  fields.slice(2).forEach((category, idx) => {
    const group = add(plot, 'div', 'category');
    add(group, 'b', '', category);
    for (const row of entries) {
      const value = row[idx + 2];
      const item = add(group, 'div', 'bar-value', value);
      item.setAttribute('aria-label', row[0] + ' ' + value);
      add(item, 'span', '').style.setProperty('--ratio', value / max);
    }
  });
}

function setupResults() {
  const tabs = all('[role=tab]');
  const panels = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));
  function activate(index) {
    tabs.forEach((tab, i) => {
      tab.setAttribute('aria-selected', String(i === index));
      tab.tabIndex = i === index ? 0 : -1;
      panels[i].hidden = i !== index;
    });
  }
  panels.forEach(drawPlot);
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => activate(i));
    tab.addEventListener('keydown', event => {
      const next = {
        ArrowLeft: (i - 1 + tabs.length) % tabs.length,
        ArrowRight: (i + 1) % tabs.length, Home: 0, End: tabs.length - 1,
      }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      activate(next);
      tabs[next].focus();
    });
  });
  activate(0);
}

function setupViewer() {
  const dialog = one('#viewer');
  if (!dialog.showModal) return; // Figure links still open the original images.
  const stage = one('.viewport', dialog);
  const zoomButtons = all('[data-scale]', dialog);
  const image = new Image();
  image.draggable = false;
  let scale = 1, mode = 'fit', x = 0, y = 0, drag;
  const bounds = (n, limit) => Math.max(-limit, Math.min(n, limit));
  function position() {
    const maxX = Math.max(0, (image.naturalWidth * scale - stage.clientWidth) / 2);
    const maxY = Math.max(0, (image.naturalHeight * scale - stage.clientHeight) / 2);
    x = bounds(x, maxX);
    y = bounds(y, maxY);
    const dx = (stage.clientWidth - image.naturalWidth * scale) / 2 + x;
    const dy = (stage.clientHeight - image.naturalHeight * scale) / 2 + y;
    image.style.transform = 'translate(' + dx + 'px,' + dy + 'px) scale(' + scale + ')';
    stage.toggleAttribute('data-pan', maxX > 0 || maxY > 0);
  }
  function zoom(next, centerX = 0, centerY = 0) {
    mode = next;
    zoomButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.scale === mode)));
    if (!image.naturalWidth || !dialog.open) return;
    const fit = Math.min((stage.clientWidth - 28) / image.naturalWidth,
                         (stage.clientHeight - 28) / image.naturalHeight, 1);
    const factor = mode === 'fit' ? fit : Number(mode);
    x = centerX + (x - centerX) * factor / scale;
    y = centerY + (y - centerY) * factor / scale;
    scale = factor;
    position();
  }
  image.addEventListener('load', () => { zoom(mode); image.hidden = false; });
  for (const link of all('[data-zoom]')) {
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      mode = 'fit';
      x = y = 0;
      image.hidden = true;
      one('#figure-title').textContent = link.dataset.title;
      const figure = link.closest('figure');
      image.alt = link.dataset.result ? one('img', link).alt :
        (one('[data-alt]', figure)?.dataset.alt || one('img', figure).alt);
      image.src = link.href;
      stage.replaceChildren(image);
      dialog.showModal();
      zoom('fit');
      if (image.complete && image.naturalWidth) image.hidden = false;
    });
  }
  zoomButtons.forEach(button => button.addEventListener('click', () => zoom(button.dataset.scale)));
  one('#close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener('close', () => { drag = null; });
  stage.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    stage.setPointerCapture(event.pointerId);
    drag = {x: event.clientX - x, y: event.clientY - y};
  });
  stage.addEventListener('pointermove', event => {
    if (!drag || !stage.hasPointerCapture(event.pointerId)) return;
    x = event.clientX - drag.x;
    y = event.clientY - drag.y;
    position();
  });
  stage.addEventListener('lostpointercapture', () => { drag = null; });
  stage.addEventListener('dblclick', event => {
    const rect = stage.getBoundingClientRect();
    zoom(mode === 'fit' ? '2' : 'fit', event.clientX - rect.left - rect.width / 2,
         event.clientY - rect.top - rect.height / 2);
  });
  dialog.addEventListener('keydown', event => {
    const move = { ArrowUp: [0,72], ArrowDown: [0,-72], ArrowLeft: [72,0], ArrowRight: [-72,0] }[event.key];
    if (move) {
      event.preventDefault();
      x += move[0]; y += move[1];
      position();
    }
    if (['0','1','2'].includes(event.key)) zoom(event.key === '0' ? 'fit' : event.key);
  });
  new ResizeObserver(() => zoom(mode)).observe(stage);
}

function setupCopy() {
  const button = one('#copy');
  const code = one('#bibtex');
  let reset;
  button.addEventListener('click', async () => {
    let success = false;
    try {
      await navigator.clipboard.writeText(code.textContent);
      success = true;
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      try { success = document.execCommand('copy'); } catch { /* Keep the selection for manual copying. */ }
      if (success) selection.removeAllRanges();
    }
    one('span', button).textContent = success ? 'Copied' : 'Selected';
    clearTimeout(reset);
    reset = setTimeout(() => { one('span', button).textContent = 'Copy'; }, 2000);
  });
}

setupNavigation();
buttons('[data-part]', button => { one('.planes').dataset.focus = button.dataset.part; });
setupExamples();
setupResults();
setupViewer();
setupCopy();

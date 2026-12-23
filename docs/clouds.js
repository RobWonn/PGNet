'use strict';

// PGN1 uses little-endian words. The scan, seeds, fine output and truth share
// one bounding sphere. Only the prior has a separate center and uniform scale.
(() => {
  const DEG = Math.PI / 180;
  const counts = [3500, 2048, 512, 2048, 2048];
  const levels = 64;

  function decode(buffer) {
    const data = new DataView(buffer);
    const n = counts.reduce((sum, count) => sum + count);
    if (buffer.byteLength !== 48 + 4 * n || data.getUint32(0) !== 0x50474e31) {
      throw new Error('Unrecognized point cloud');
    }
    const angle = offset => data.getFloat32(offset, true) * DEG;
    const [elevation, yaw, pitch] = [4, 8, 12].map(angle);
    const cos = Math.cos(elevation), sin = Math.sin(elevation);
    // Bytes 16–47 retain the two source transforms (center x, y, z, radius).
    // The xyz display coordinates are already normalized, 10 bits per axis.
    let cursor = 48;
    const clouds = counts.map(count => {
      const xyz = new Float32Array(count * 3);
      for (let i = 0; i < xyz.length; i += 3) {
        const word = data.getUint32(cursor, true);
        cursor += 4;
        const y = ((word >>> 10) & 1023) / 511.5 - 1;
        const z = ((word >>> 20) & 1023) / 511.5 - 1;
        xyz[i] = (word & 1023) / 511.5 - 1;
        // One camera basis for all five arrays, including the unaligned prior.
        xyz[i + 1] = y * cos + z * sin;
        xyz[i + 2] = z * cos - y * sin;
      }
      return xyz;
    });
    const [scan, prior, coarse, fine, truth] = clouds;
    return {yaw, pitch, scan, prior, coarse, fine, truth};
  }

  function palette(far, mid, near) {
    return Array.from({length: levels}, (_, i) => {
      const t = i / (levels - 1);
      const [a, b] = t < .5 ? [far, mid] : [mid, near];
      return a.map((v, k) => Math.round(v + (b[k] - v) * (t < .5 ? 2 * t : 2 * t - 1)));
    });
  }
  const colors = [
    palette([165, 212, 240], [47, 115, 195], [12, 57, 127]),
    palette([175, 192, 236], [93, 111, 180], [42, 51, 111]),
    palette([127, 220, 194], [8, 141, 116], [1, 61, 67]),
    palette([179, 199, 216], [88, 113, 134], [22, 40, 57]),
  ];

  const section = one('#qualitative');
  const figure = one('#clouds');
  const container = one('.cloud-rows', figure);
  const first = one('.cloud-grid', container);
  const play = one('#play');
  const status = one('#cloud-status');
  const cache = new Map();
  let selected = one('[data-sample][aria-pressed="true"]');
  let displayed = selected;
  let drag, pendingFrame;
  let stage = 'fine', playing = true;

  // Keep the first example as the non-scripted figure. The other two rows
  // share its structure, but get their own cameras and canvas buffers.
  if (!window.fetch || location.protocol === 'file:') return;
  const template = first.cloneNode(true);
  all('img', template).forEach(img => img.remove());
  const rows = [first, template, template.cloneNode(true)].map(grid => {
    const contexts = all('canvas', grid).map(canvas => canvas.getContext('2d', {alpha: false}));
    return {grid, contexts, visible: false, previous: 0, dirty: false};
  });
  if (rows.some(row => row.contexts.includes(null))) return;
  container.append(...rows.slice(1).map(row => row.grid));

  // Reuse one scratch buffer. Binning by camera depth makes drawing linear
  // in the point count. Render small antialiased circles directly into a
  // reusable Canvas buffer to avoid thousands of arc paths per frame.
  const frames = new Map();
  const pixels = new Float32Array(2 * Math.max(...counts));
  const next = new Int16Array(Math.max(...counts));
  const heads = new Int16Array(levels);
  function draw(ctx, xyz, shades, radius, cy, sy, cp, sp) {
    const size = ctx.canvas.width;
    const center = size / 2, scale = size * .476;
    heads.fill(-1);
    for (let i = 0, j = 0; i < xyz.length; i += 3, j++) {
      const x = xyz[i], y = xyz[i + 1], z = xyz[i + 2];
      const depth = z * cy - x * sy;
      pixels[j * 2] = center + scale * (x * cy + z * sy);
      pixels[j * 2 + 1] = center - scale * (y * cp - depth * sp);
      const bin = Math.round((levels - 1) * (.5 + .5 * (y * sp + depth * cp)));
      next[j] = heads[bin];
      heads[bin] = j;
    }
    if (!frames.has(ctx) || frames.get(ctx).width !== size) frames.set(ctx, ctx.createImageData(size, size));
    const frame = frames.get(ctx), rgba = frame.data;
    rgba.fill(255);
    for (let bin = 0; bin < levels; bin++) {
      if (heads[bin] < 0) continue;
      const r = size * radius * (.82 + .36 * bin / (levels - 1));
      const [red, green, blue] = shades[bin];
      for (let i = heads[bin]; i >= 0; i = next[i]) {
        const x = pixels[i * 2] - .5, y = pixels[i * 2 + 1] - .5;
        for (let row = Math.ceil(y - r - .5); row <= y + r + .5; row++) {
          const dy = row - y;
          for (let col = Math.ceil(x - r - .5); col <= x + r + .5; col++) {
            const dx = col - x;
            const coverage = Math.min(1, r + .5 - Math.sqrt(dx * dx + dy * dy));
            if (coverage <= 0) continue;
            const k = 4 * (row * size + col);
            rgba[k] += (red - rgba[k]) * coverage;
            rgba[k + 1] += (green - rgba[k + 1]) * coverage;
            rgba[k + 2] += (blue - rgba[k + 2]) * coverage;
          }
        }
      }
    }
    ctx.putImageData(frame, 0, 0);
  }

  function paint(row) {
    const {sample, yaw, pitch} = row;
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const buffers = [sample.scan, sample.prior, sample[stage], sample.truth];
    // Smaller dots keep the thin wing surfaces legible.
    const radius = sample.airplane ? .0039 : .0051;
    const radii = [.0042, radius, stage === 'coarse' ? .0079 : radius, radius];
    row.contexts.forEach((ctx, i) => {
      draw(ctx, buffers[i], colors[i], radii[i], cy, sy, cp, sp);
    });
    row.dirty = false;
    if (!row.grid.classList.contains('live')) row.grid.classList.add('live');
  }

  // Only run an animation loop while at least one row is in view.
  // A data, camera or size change still gets one frame when paused.
  function render(time) {
    pendingFrame = 0;
    if (figure.hidden || document.hidden) return;
    for (const row of rows) {
      if (!row.sample) continue;
      if (playing && row.visible) {
        if (row.previous) row.yaw += Math.min(time - row.previous, 60) * .00032;
        row.previous = time;
        row.dirty = true;
        schedule();
      }
      if (row.dirty) paint(row);
    }
  }
  function schedule() {
    if (!pendingFrame) pendingFrame = requestAnimationFrame(render);
  }
  function resize() {
    const ratio = Math.min(2.5, Math.max(2, devicePixelRatio));
    // On phones the prediction and truth tiles are wider than the inputs.
    const sizes = rows[0].contexts.map(ctx => Math.round(ctx.canvas.parentElement.clientWidth * ratio));
    sizes.forEach((size, i) => {
      if (!size || size === rows[0].contexts[i].canvas.width) return;
      for (const row of rows) {
        const canvas = row.contexts[i].canvas;
        canvas.width = canvas.height = size;
        row.dirty = true;
      }
      schedule();
    });
  }
  function restartClock() {
    for (const row of rows) row.previous = 0;
    schedule();
  }
  function setPlaying(on) {
    playing = on;
    const verb = playing ? 'Pause' : 'Play';
    one('span', play).textContent = verb;
    play.setAttribute('aria-label', verb + ' rotation');
    one('use', play).setAttribute('href', playing ? '#i-pause' : '#i-play');
    restartClock();
  }
  function resetCamera(row) {
    row.yaw = row.sample.yaw;
    row.pitch = row.sample.pitch;
    row.dirty = true;
  }
  function describe() {
    const output = stage === 'fine' ? 'Fine output · 2,048 points' : 'Coarse seeds · 512 points';
    const labels = ['Partial scan, 3,500 points', 'Unaligned TRELLIS prior, 2,048 points',
      'PGNet ' + output, 'Ground truth, 2,048 points'];
    for (const {contexts, sample} of rows) {
      if (!sample) continue;
      contexts.forEach(({canvas}, i) => canvas.setAttribute('aria-label', sample.label + ' · ' + labels[i]));
    }
    one('#stage-caption').textContent = output;
    status.textContent = displayed.textContent + ' · 3 examples · PGNet ' + output;
  }

  async function fetchSample(id, label) {
    const base = 'media/clouds/' + id;
    const url = base + '.png?v=4';
    const poster = one('.sample-rgb', first);
    const rgb = poster.getAttribute('src') === url ? poster : new Image();
    rgb.loading = 'eager';
    if (!rgb.src) rgb.src = url;
    const [response] = await Promise.all([fetch(base + '.bin'), rgb.decode()]);
    if (!response.ok) throw new Error('3D sample unavailable');
    rgb.className = 'sample-rgb';
    rgb.alt = label + ' · single RGB input view';
    return {...decode(await response.arrayBuffer()), label, rgb, airplane: id.startsWith('02691156_')};
  }

  async function choose(button) {
    selected = button;
    const error = one('#cloud-error');
    error.hidden = true;
    container.setAttribute('aria-busy', 'true');
    if (!cache.has(button)) {
      const ids = button.dataset.sample.split(' ');
      const labels = button.dataset.labels.split('|');
      cache.set(button, Promise.all(ids.map((id, i) => fetchSample(id, labels[i]))));
    }
    try {
      const loaded = await cache.get(button);
      // Swap the three examples together, even on rapid category changes.
      if (button !== selected) return;
      displayed = button;
      rows.forEach((row, i) => {
        const sample = loaded[i];
        row.sample = sample;
        one('.cloud-square', row.grid).replaceChildren(sample.rgb);
        row.grid.setAttribute('aria-label', sample.label + '. Drag or use arrow keys to rotate this row. Home resets its view.');
        resetCamera(row);
      });
      describe();
      restartClock();
    } catch {
      cache.delete(button);
      if (button === selected) {
        button.setAttribute('aria-pressed', 'false');
        displayed.setAttribute('aria-pressed', 'true');
        one('span', error).textContent = 'Couldn’t load the ' + button.textContent.toLowerCase() + ' examples.';
        error.hidden = false;
      }
    } finally {
      if (button === selected) container.setAttribute('aria-busy', 'false');
    }
  }

  buttons('[data-mode]', button => {
    const show3D = button.dataset.mode === 'clouds';
    figure.hidden = one('#cloud-caption').hidden = !show3D;
    one('#gallery').hidden = one('#example-caption').hidden = show3D;
    if (show3D) {
      resize();
      restartClock();
    }
  });
  buttons('[data-sample]', choose);
  buttons('[data-stage]', button => {
    stage = button.dataset.stage;
    for (const row of rows) row.dirty = true;
    describe();
    schedule();
  });
  one('#retry').addEventListener('click', () => selected.click());
  one('#reset-view').addEventListener('click', () => {
    for (const row of rows) if (row.sample) resetCamera(row);
    setPlaying(false);
  });
  play.addEventListener('click', () => setPlaying(!playing));

  function rotate(row, dx, dy) {
    row.yaw += dx;
    row.pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, row.pitch + dy));
    row.dirty = true;
    schedule();
  }
  function attachControls(row) {
    const {grid} = row;
    grid.tabIndex = 0;
    grid.addEventListener('pointerdown', event => {
      if (!row.sample || !event.isPrimary || event.button !== 0 || !event.target.matches('canvas')) return;
      drag = {id: event.pointerId, x: event.clientX, y: event.clientY, speed: Math.PI / event.target.clientWidth};
      grid.setPointerCapture(drag.id);
    });
    grid.addEventListener('pointermove', event => {
      if (!drag || drag.id !== event.pointerId) return;
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      if (!drag.active) {
        // Leave vertical touch scrolling to the browser without pausing playback.
        if (event.pointerType === 'touch' && Math.abs(dx) < Math.max(4, Math.abs(dy))) return;
        drag.active = true;
        setPlaying(false);
        grid.classList.add('dragging');
      }
      rotate(row, dx * drag.speed, dy * drag.speed);
      drag.x = event.clientX;
      drag.y = event.clientY;
    });
    // Cancel the browser's fling only after a horizontal drag has started.
    // Otherwise the first tap on Play after a fast swipe can be swallowed.
    grid.addEventListener('touchmove', event => {
      if (drag?.active && event.touches.length === 1 && event.cancelable) event.preventDefault();
    }, {passive: false});
    grid.addEventListener('lostpointercapture', event => {
      if (!drag || drag.id !== event.pointerId) return;
      drag = null;
      grid.classList.remove('dragging');
    });
    grid.addEventListener('keydown', event => {
      if (!row.sample) return;
      const delta = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key];
      if (!delta && event.key !== 'Home') return;
      event.preventDefault();
      setPlaying(false);
      if (delta) rotate(row, delta[0] * DEG * 8, delta[1] * DEG * 8);
      else resetCamera(row);
    });
  }

  section.classList.add('enhanced');
  one('#gallery').hidden = true;
  one('.view-switch').hidden = false;
  rows.forEach(attachControls);
  setPlaying(true);
  resize();
  if (window.ResizeObserver) {
    const observer = new ResizeObserver(resize);
    for (const ctx of rows[0].contexts) observer.observe(ctx.canvas.parentElement);
  } else {
    window.addEventListener('resize', resize);
  }
  document.addEventListener('visibilitychange', restartClock);
  if (window.IntersectionObserver) {
    const preload = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return;
      preload.disconnect();
      if (!cache.size) choose(selected);
    }, {rootMargin: '120px'});
    preload.observe(container);
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        const row = rows.find(r => r.grid === entry.target);
        row.visible = entry.isIntersecting;
        row.previous = 0;
      }
      schedule();
    });
    for (const row of rows) observer.observe(row.grid);
  } else {
    for (const row of rows) row.visible = true;
    choose(selected);
  }
})();

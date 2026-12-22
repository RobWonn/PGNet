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

  function palette(far, near) {
    return Array.from({length: levels}, (_, i) => {
      return far.map((v, k) => Math.round(v + (near[k] - v) * i / (levels - 1)));
    });
  }
  const colors = [
    palette([161, 202, 237], [19, 78, 153]),
    palette([179, 194, 226], [55, 72, 132]),
    palette([137, 219, 195], [0, 100, 89]),
    palette([175, 192, 205], [32, 51, 68]),
  ];

  const section = one('#qualitative');
  const figure = one('#clouds');
  const grid = one('.cloud-grid');
  const play = one('#play');
  const status = one('#cloud-status');
  const canvases = all('canvas', grid);
  const contexts = canvases.map(el => el.getContext('2d', {alpha: false}));
  if (contexts.some(ctx => !ctx) || !window.fetch || location.protocol === 'file:') return;
  const cache = new Map();
  let selected = one('[data-sample][aria-pressed="true"]');
  let displayed = selected;
  let sample, drag, previous, pendingFrame;
  let yaw = 0, pitch = 0, stage = 'fine', playing = false, visible = false;

  // Reuse one scratch buffer. Binning by camera depth makes drawing linear
  // in the point count. Render small antialiased circles directly into a
  // reusable Canvas buffer to avoid thousands of arc paths per frame.
  const frames = new Map();
  const pixels = new Float32Array(2 * Math.max(...counts));
  const next = new Int16Array(Math.max(...counts));
  const heads = new Int16Array(levels);
  function draw(ctx, xyz, shades, radius, cy, sy, cp, sp) {
    const size = ctx.canvas.width;
    const center = size / 2, scale = size * .462;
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

  function render(time) {
    pendingFrame = 0;
    if (!sample || figure.hidden || document.hidden) return;
    if (playing && visible) {
      if (previous) yaw += Math.min(time - previous, 60) * .00032;
      previous = time;
      invalidate();
    }
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const buffers = [sample.scan, sample.prior, sample[stage], sample.truth];
    contexts.forEach((ctx, i) => {
      const radius = i === 0 ? .0048 : i === 2 && stage === 'coarse' ? .0082 : .0059;
      draw(ctx, buffers[i], colors[i], radius, cy, sy, cp, sp);
    });
    grid.classList.add('live');
  }
  function invalidate() {
    if (!pendingFrame) pendingFrame = requestAnimationFrame(render);
  }
  function resize() {
    const ratio = Math.min(3, Math.max(2, devicePixelRatio));
    for (const canvas of canvases) {
      const size = Math.round(canvas.parentElement.clientWidth * ratio);
      if (size && size !== canvas.width) canvas.width = canvas.height = size;
    }
    invalidate();
  }
  function setPlaying(on) {
    playing = on;
    previous = 0;
    const verb = playing ? 'Pause' : 'Play';
    one('span', play).textContent = verb;
    play.setAttribute('aria-label', verb + ' rotation');
    one('use', play).setAttribute('href', playing ? '#i-pause' : '#i-play');
    invalidate();
  }
  function reset() {
    if (!sample) return;
    yaw = sample.yaw;
    pitch = sample.pitch;
    setPlaying(false);
  }
  function describe() {
    const category = displayed.textContent;
    const output = stage === 'fine' ? 'fine output, 2,048 points' : 'coarse seeds, 512 points';
    const labels = ['Partial scan, 3,500 points', 'Unaligned TRELLIS prior, 2,048 points',
      'PGNet ' + output, 'Ground truth, 2,048 points'];
    canvases.forEach((el, i) => el.setAttribute('aria-label', category + ' · ' + labels[i]));
    status.textContent = category + ' · PGNet ' + output;
  }

  async function fetchSample(button) {
    const base = 'media/clouds/' + button.dataset.sample;
    const img = new Image();
    img.src = base + '.png';
    const [response] = await Promise.all([fetch(base + '.bin'), img.decode()]);
    if (!response.ok) throw new Error('3D sample unavailable');
    return decode(await response.arrayBuffer());
  }
  async function choose(button) {
    selected = button;
    const error = one('#cloud-error');
    error.hidden = true;
    grid.setAttribute('aria-busy', 'true');
    if (!cache.has(button)) cache.set(button, fetchSample(button));
    try {
      const loaded = await cache.get(button);
      // A later selection may have finished loading while this one was in flight.
      if (button !== selected) return;
      displayed = button;
      sample = loaded;
      const rgb = one('#sample-rgb');
      const url = 'media/clouds/' + button.dataset.sample + '.png';
      if (rgb.getAttribute('src') !== url) rgb.src = url;
      rgb.alt = button.textContent + ' · single RGB input view';
      rgb.style.transform = button.dataset.frame;
      yaw = sample.yaw;
      pitch = sample.pitch;
      previous = 0;
      describe();
      resize();
    } catch {
      cache.delete(button);
      if (button === selected) {
        button.setAttribute('aria-pressed', 'false');
        displayed.setAttribute('aria-pressed', 'true');
        one('span', error).textContent = 'Couldn’t load the ' + button.textContent.toLowerCase() + ' sample.';
        error.hidden = false;
      }
    } finally {
      if (button === selected) grid.setAttribute('aria-busy', 'false');
    }
  }

  buttons('[data-mode]', button => {
    const show3D = button.dataset.mode === 'clouds';
    figure.hidden = one('#cloud-caption').hidden = !show3D;
    one('#gallery').hidden = one('#example-caption').hidden = show3D;
    if (show3D) {
      previous = 0;
      resize();
    }
  });
  buttons('[data-sample]', choose);
  buttons('[data-stage]', button => {
    stage = button.dataset.stage;
    describe();
    invalidate();
  });
  one('#retry').addEventListener('click', () => selected.click());
  one('#reset-view').addEventListener('click', reset);
  play.addEventListener('click', () => setPlaying(!playing));

  function rotate(dx, dy) {
    yaw += dx;
    pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, pitch + dy));
    invalidate();
  }
  // A touch drag on a canvas is never a page fling. Otherwise Chromium
  // can consume the next tap (e.g. Reset view) to stop inertial scrolling.
  for (const canvas of canvases) {
    canvas.addEventListener('touchstart', event => {
      if (event.cancelable) event.preventDefault();
    }, {passive: false});
  }
  grid.addEventListener('pointerdown', event => {
    if (!sample || !event.isPrimary || event.button !== 0 || !event.target.matches('canvas')) return;
    setPlaying(false);
    drag = {id: event.pointerId, x: event.clientX, y: event.clientY, width: event.target.clientWidth};
    grid.setPointerCapture(drag.id);
    grid.classList.add('dragging');
  });
  grid.addEventListener('pointermove', event => {
    if (!drag || drag.id !== event.pointerId) return;
    const speed = Math.PI / drag.width;
    rotate((event.clientX - drag.x) * speed, (event.clientY - drag.y) * speed);
    drag.x = event.clientX;
    drag.y = event.clientY;
  });
  grid.addEventListener('lostpointercapture', event => {
    if (!drag || drag.id !== event.pointerId) return;
    drag = null;
    grid.classList.remove('dragging');
  });
  grid.addEventListener('keydown', event => {
    if (event.key === 'Home') return reset();
    const delta = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key];
    if (!delta) return;
    event.preventDefault();
    setPlaying(false);
    rotate(delta[0] * DEG * 8, delta[1] * DEG * 8);
  });

  section.classList.add('enhanced');
  one('#gallery').hidden = true;
  one('.view-switch').hidden = false;
  setPlaying(true);
  grid.tabIndex = 0;
  grid.setAttribute('aria-label', 'Drag a point cloud or use the arrow keys to rotate all views. Home resets the camera.');
  if (window.ResizeObserver) new ResizeObserver(resize).observe(grid);
  else window.addEventListener('resize', resize);
  document.addEventListener('visibilitychange', () => { previous = 0; invalidate(); });
  if (window.IntersectionObserver) {
    const preload = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return;
      preload.disconnect();
      if (!cache.size) choose(selected);
    }, {rootMargin: '120px'});
    preload.observe(grid);
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      previous = 0;
      invalidate();
    }).observe(grid);
  } else {
    visible = true;
    choose(selected);
  }
})();

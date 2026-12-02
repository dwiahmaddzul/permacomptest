// Live camera: YOLO26n detection on camera frames plus a small tracker that
// gives each object an ID (tracking by detection: IoU matching with a
// constant-velocity guess, the idea behind SORT). Frames are drawn to a canvas
// on this page only; nothing is recorded, stored or sent.
import { createDetector, iou } from './vision.js';
import { summarize } from './util.js';

export class IouTracker {
  constructor({ iouThr = 0.25, maxAge = 8 } = {}) {
    this.iouThr = iouThr;
    this.maxAge = maxAge;
    this.tracks = [];
    this.nextId = 1;
  }

  update(dets) {
    for (const t of this.tracks) {
      t.x1 += t.vx; t.x2 += t.vx; t.y1 += t.vy; t.y2 += t.vy;
      t.age++;
    }
    const pairs = [];
    this.tracks.forEach((t, i) => dets.forEach((d, j) => {
      if (t.cls !== d.cls) return;
      const v = iou(t, d);
      if (v >= this.iouThr) pairs.push([v, i, j]);
    }));
    pairs.sort((a, b) => b[0] - a[0]);
    const usedT = new Set();
    const usedD = new Set();
    for (const [, i, j] of pairs) {
      if (usedT.has(i) || usedD.has(j)) continue;
      usedT.add(i);
      usedD.add(j);
      const t = this.tracks[i];
      const d = dets[j];
      const cx = (d.x1 + d.x2) / 2;
      const cy = (d.y1 + d.y2) / 2;
      t.vx = 0.6 * t.vx + 0.4 * (cx - t.cx);
      t.vy = 0.6 * t.vy + 0.4 * (cy - t.cy);
      Object.assign(t, { x1: d.x1, y1: d.y1, x2: d.x2, y2: d.y2, cx, cy, score: d.score, label: d.label, age: 0, hits: t.hits + 1 });
    }
    dets.forEach((d, j) => {
      if (usedD.has(j)) return;
      this.tracks.push({ ...d, id: this.nextId++, cx: (d.x1 + d.x2) / 2, cy: (d.y1 + d.y2) / 2, vx: 0, vy: 0, age: 0, hits: 1 });
    });
    this.tracks = this.tracks.filter((t) => t.age <= this.maxAge);
    return this.tracks.filter((t) => t.age === 0);
  }
}

function draw(canvas, video, tracks, colors) {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (!vw || !vh) return;
  const w = canvas.clientWidth || 640;
  const h = Math.round((vh / vw) * w);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(w * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.height = `${h}px`;
  }
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.drawImage(video, 0, 0, w, h);
  const s = w / vw;
  g.lineWidth = 2;
  g.font = '600 13px system-ui, sans-serif';
  g.textBaseline = 'top';
  for (const t of tracks) {
    const x = t.x1 * s;
    const y = t.y1 * s;
    g.strokeStyle = colors.box;
    g.strokeRect(x, y, (t.x2 - t.x1) * s, (t.y2 - t.y1) * s);
    const text = `#${t.id} ${t.label}`;
    const tw = g.measureText(text).width + 8;
    const ty = y > 18 ? y - 18 : y;
    const tx = Math.max(0, Math.min(x - 1, w - tw));
    g.fillStyle = colors.box;
    g.fillRect(tx, ty, tw, 18);
    g.fillStyle = colors.text;
    g.fillText(text, tx + 4, ty + 2);
  }
}

// Run for `seconds` (or until signal aborts). The first two seconds warm up and
// are left out of the speed numbers. onStatus: 'camera' | 'model' | 'running'.
export async function runCameraLive({ video, canvas, seconds = 15, threads, size = 320, model = 'yolo26n', colors, onStatus, onTick, signal } = {}) {
  onStatus?.('camera');
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: 'environment' }, width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  let det = null;
  try {
    video.muted = true;
    video.playsInline = true;
    video.srcObject = stream;
    await video.play();
    onStatus?.('model');
    det = await createDetector(model, { threads, size, signal });
    onStatus?.('running');
    const tracker = new IouTracker();
    const loop = [];
    const infer = [];
    let frames = 0;
    let maxTracks = 0;
    const t0 = performance.now();
    let steadyFrames = 0;
    let steadyStart = null;
    while (!signal?.aborted && performance.now() - t0 < seconds * 1000) {
      const tf = performance.now();
      const { dets, inferMs } = await det.detect(video);
      const tracks = tracker.update(dets);
      draw(canvas, video, tracks, colors);
      frames++;
      maxTracks = Math.max(maxTracks, tracks.length);
      const now = performance.now();
      if (now - t0 >= 2000) {
        if (steadyStart == null) steadyStart = tf;
        steadyFrames++;
        loop.push(now - tf);
        infer.push(inferMs);
      }
      const fps = steadyStart != null && now > steadyStart ? (steadyFrames * 1000) / (now - steadyStart) : null;
      onTick?.({ elapsed: (now - t0) / 1000, fps, tracks: tracks.length, ids: tracker.nextId - 1 });
      await new Promise((r) => requestAnimationFrame(() => r()));
    }
    const end = performance.now();
    return {
      ok: true,
      seconds: (end - t0) / 1000,
      frames,
      fps: steadyStart != null && steadyFrames ? (steadyFrames * 1000) / (end - steadyStart) : null,
      loop: loop.length ? summarize(loop) : null,
      infer: infer.length ? summarize(infer) : null,
      width: video.videoWidth,
      height: video.videoHeight,
      size,
      model,
      ids: tracker.nextId - 1,
      maxTracks,
    };
  } finally {
    stream.getTracks().forEach((t) => t.stop());
    video.srcObject = null;
    await det?.release();
  }
}

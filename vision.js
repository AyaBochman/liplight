// The only network requests are for the face tracker and its runtime.
const VISION = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const SIZE = 88;
const RGB_SIZE = 96;
const READY = 'Face in view';
const LOST = 'Center your face';

// MediaPipe Face Mesh contours, ordered around each lip boundary.
const OUTER = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146];
const INNER = [78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95];

function mean(points) {
  let x = 0, y = 0;
  for (const p of points) { x += p.x; y += p.y; }
  return {x: x / points.length, y: y / points.length};
}

function centered(points) {
  const c = mean(points);
  return points.map(p => ({x: p.x - c.x, y: p.y - c.y}));
}

// Eye centers, nose and lips from Auto-AVSR's 20words_mean_face.npy.
const REFERENCE = centered([
  {x: 102.073943, y: 94.272304}, {x: 156.361305, y: 93.578156},
  {x: 129.003738, y: 135.903430}, {x: 129.313373, y: 157.822996}
]);

// Least-squares similarity fit. Positive determinant preserves the unmirrored
// source, even when the preview is mirrored with CSS.
function crop(context, source, points, center) {
  let dot = 0, cross = 0, norm = 0;
  for (let i = 0; i < points.length; i++) {
    const p = points[i], q = REFERENCE[i];
    dot += p.x * q.x + p.y * q.y;
    cross += p.x * q.y - p.y * q.x;
    norm += p.x * p.x + p.y * p.y;
  }
  const a = dot / norm, b = cross / norm;
  const x = center.x + points[3].x, y = center.y + points[3].y;
  context.resetTransform();
  context.clearRect(0, 0, SIZE, SIZE);
  context.setTransform(a, b, -b, a, SIZE/2 - a*x + b*y, SIZE/2 - b*x - a*y);
  context.drawImage(source, 0, 0);
  const rgba = context.getImageData(0, 0, SIZE, SIZE).data;
  const pixels = new Uint8Array(SIZE * SIZE);
  for (let i = 0, j = 0; i < pixels.length; i++, j += 4) {
    pixels[i] = (77 * rgba[j] + 150 * rgba[j+1] + 29 * rgba[j+2] + 128) >> 8;
  }
  return pixels;
}

// MultiVSR uses an unmirrored RGB square. MediaPipe measures the face
// outline, so leave a 10% margin on each side to match the sample tracks.
function cropRGB(context, source, face, w, h, middle, boxes) {
  let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
  for (const p of face) {
    left = Math.min(left, p.x * w);
    right = Math.max(right, p.x * w);
    top = Math.min(top, p.y * h);
    bottom = Math.max(bottom, p.y * h);
  }
  // Use only past measurements for the median. Offsets from the current
  // eyes let the crop follow a moving head without delaying any frames.
  boxes.push({
    x: (left + right) / 2 - middle.x,
    y: (top + bottom) / 2 - middle.y,
    size: Math.max(right - left, bottom - top)
  });
  if (boxes.length > 13) boxes.shift();
  function median(key) {
    const values = boxes.map(box => box[key]).sort((a,b) => a-b);
    return (values[Math.floor((values.length-1)/2)] + values[Math.floor(values.length/2)]) / 2;
  }
  const side = 1.2 * median('size');
  const x = middle.x + median('x') - side / 2;
  const y = middle.y + median('y') - side / 2;
  context.resetTransform();
  if (x < 0 || y < 0 || x + side > w || y + side > h) {
    context.fillStyle = '#6e6e6e';
    context.fillRect(0, 0, RGB_SIZE, RGB_SIZE);
  }
  context.drawImage(source, x, y, side, side, 0, 0, RGB_SIZE, RGB_SIZE);
  const rgba = context.getImageData(0, 0, RGB_SIZE, RGB_SIZE).data;
  const pixels = new Uint8Array(RGB_SIZE * RGB_SIZE * 3);
  for (let i = 0, j = 0; i < pixels.length; i += 3, j += 4) {
    pixels[i] = rgba[j];
    pixels[i+1] = rgba[j+1];
    pixels[i+2] = rgba[j+2];
  }
  return pixels;
}

async function createDetector() {
  const [{FilesetResolver, FaceLandmarker}, modelAssetBuffer] = await Promise.all([
    import(VISION + '/vision_bundle.mjs'),
    fetch(MODEL, {credentials: 'omit'}).then(async response => {
      if (!response.ok) throw new Error('Could not download the face tracker.');
      return new Uint8Array(await response.arrayBuffer());
    }),
  ]);
  const files = await FilesetResolver.forVisionTasks(VISION + '/wasm');
  const create = delegate => FaceLandmarker.createFromOptions(files, {
    baseOptions: {modelAssetBuffer, delegate},
    runningMode: 'VIDEO',
    numFaces: 2,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: false
  });
  try { return await create('GPU'); }
  catch { return create('CPU'); }
}

export class Tracker {
  constructor() {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = SIZE;
    this.context = canvas.getContext('2d', {alpha: false, willReadFrequently: true});
    this.timestamp = -1;
    this.reset();
  }

  async load() {
    if (this.detector) return;
    this.loading ??= createDetector();
    try { this.detector = await this.loading; }
    finally { this.loading = null; }
  }

  reset() {
    this.previous = null;
    this.context.resetTransform();
    this.context.clearRect(0, 0, RGB_SIZE, RGB_SIZE);
    // Keep detector timestamps monotonic when the next camera starts at 0.
  }

  process(source, time, multilingual = false) {
    if (!this.detector) throw new Error('Load the face tracker before reading frames.');
    const w = source.videoWidth ?? source.width, h = source.videoHeight ?? source.height;
    if (!w || !h || source.readyState < 2 || !Number.isFinite(time)) {
      return {status: LOST, frame: null};
    }
    this.timestamp = Math.max(this.timestamp + 1, Math.round(performance.now()));
    const faces = this.detector.detectForVideo(source, this.timestamp).faceLandmarks;
    if (faces.length !== 1) {
      this.reset();
      return {status: faces.length ? 'One face at a time' : LOST, frame: null};
    }

    const face = faces[0];
    const point = i => ({x: face[i].x * w, y: face[i].y * h});
    // Eye names refer to image coordinates. Use eyelids, so gaze shifts
    // don't move the anchors.
    const leftEye = mean([33,133,159,145].map(point));
    const rightEye = mean([362,263,386,374].map(point));
    const dx = rightEye.x - leftEye.x, dy = rightEye.y - leftEye.y;
    const span = Math.hypot(dx, dy);
    if (span < 44) return {status: 'Move closer', frame: null};

    const nose = point(1), middle = mean([leftEye, rightEye]);
    const yaw = ((nose.x-middle.x)*dx + (nose.y-middle.y)*dy) / (span*span);
    // Keep useful views through small head turns. Reject strong profiles
    // where the nose is beyond the eye line or the mouth leaves the image.
    if (Math.abs(yaw) > 0.52 || dx < 0.74*span) {
      return {status: 'Face the camera', frame: null};
    }
    const outer = OUTER.map(point), inner = INNER.map(point), lips = mean(outer);
    if (lips.x < 0.49*span || w-lips.x < 0.49*span || h-lips.y < 0.32*span ||
        leftEye.y < 0 || rightEye.y < 0 || outer.some(p => p.x<0 || p.y<0 || p.x>=w || p.y>=h)) {
      return {status: LOST, frame: null};
    }

    const size = multilingual ? RGB_SIZE : SIZE;
    const canvas = this.context.canvas;
    if (canvas.width !== size) canvas.width = canvas.height = size;
    const prev = this.previous;
    const continuous = prev && prev.w === w && prev.h === h && time > prev.time && time-prev.time < 0.22;
    if (multilingual) {
      const boxes = continuous && prev.boxes ? prev.boxes : [];
      const pixels = cropRGB(this.context, source, face, w, h, middle, boxes);
      this.previous = {boxes, time, w, h};
      return {status: READY, frame: {time, pixels, mouth: {outer, inner, leftEye, rightEye}}};
    }

    // Smooth only the relative positions. Head translation follows the
    // current frame immediately, without buffering camera images.
    const anchors = [leftEye, rightEye, nose, lips];
    const points = centered(anchors);
    if (continuous && prev.points) {
      const keep = Math.exp(-(time - prev.time) / 0.11);
      points.forEach((p, i) => {
        p.x += keep * (prev.points[i].x - p.x);
        p.y += keep * (prev.points[i].y - p.y);
      });
    }
    this.previous = {points, time, w, h};
    const pixels = crop(this.context, source, points, mean(anchors));
    return {status: READY, frame: {time, pixels, mouth: {outer, inner, leftEye, rightEye}}};
  }
}

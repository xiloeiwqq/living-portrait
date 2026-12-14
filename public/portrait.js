// Feature positions are measured in the pixels of assets/portrait.png.
const mouth = { x: 398, y: 225, width: 92, height: 67, center: 443 };
const eyes = [
  { x: 393, y: 177, width: 47, height: 26, center: 417, line: 188 },
  { x: 451, y: 177, width: 47, height: 27, center: 474, line: 189 },
];

const smile = [0, 1];
const closed = [-.86, .92];
const consonant = [.22, .97];
const shapes = new Map([
  ...Array.from("aɑæʌɐ", (phone) => [phone, [.99, 1.04]]),
  ...Array.from("oɔɵɒ", (phone) => [phone, [.77, .68]]),
  ...Array.from("uʊw", (phone) => [phone, [.49, .62]]),
  ...Array.from("iɪɨeɛəɘj", (phone) => [phone, [.46, 1.13]]),
  ...Array.from("mbp", (phone) => [phone, closed]),
  ...Array.from("fv", (phone) => [phone, [-.23, .92]]),
]);

const mix = (a, b, t) => a + (b - a) * t;
const clamp = (x, min, max) => Math.min(max, Math.max(min, x));

function phonemeShape(phone) {
  if (/^[ˈˌːʲʷ͡]+$/u.test(phone)) return null;
  if (/^[\s_^$.,!?;:…()«»—–-]*$/u.test(phone)) return closed;
  return shapes.get(phone.normalize("NFD")[0]) || consonant;
}

function fromPhonemes(timings) {
  const cues = timings.map(([end, phone], index) => ({
    start: timings[index - 1]?.[0] ?? 0,
    end,
    pose: phonemeShape(phone),
  }));
  for (let index = cues.length - 1; index >= 0; index--) {
    cues[index].pose ??= cues[index + 1]?.pose ?? consonant;
  }
  return (time) => {
    let first = 0;
    let last = cues.length;
    while (first < last) {
      const middle = Math.floor((first + last) / 2);
      if (time < cues[middle].end) last = middle;
      else first = middle + 1;
    }
    const cue = cues[first];
    if (!cue) return closed;
    const window = Math.min(.035, (cue.end - cue.start) / 2);
    if (window === 0) return cue.pose;
    const onset = time - cue.start;
    const release = cue.end - time;
    const neighbor = onset < release ? cues[first - 1] : cues[first + 1];
    const weight = clamp(.5 - Math.min(onset, release) / (2 * window), 0, .5);
    const next = neighbor?.pose ?? closed;
    return [mix(cue.pose[0], next[0], weight), mix(cue.pose[1], next[1], weight)];
  };
}

export async function speechMotion(blob, timings) {
  if (timings?.length) return fromPhonemes(timings);

  // Voices without phoneme timing can still follow the energy of the same recording.
  try {
    const decoder = new OfflineAudioContext(1, 1, 16000);
    const decoded = await decoder.decodeAudioData(await blob.arrayBuffer());
    const samples = decoded.getChannelData(0);
    const step = Math.round(decoded.sampleRate * .025);
    const energy = [];
    for (let i = 0; i < samples.length; i += step) {
      let sum = 0;
      const end = Math.min(i + step, samples.length);
      for (let j = i; j < end; j++) sum += samples[j] ** 2;
      energy.push(Math.sqrt(sum / (end - i)));
    }
    return (time) => {
      const frame = time * decoded.sampleRate / step;
      const index = Math.floor(frame);
      const level = mix(energy[index] ?? 0, energy[index + 1] ?? 0, frame - index);
      return [mix(-.65, .9, clamp((level - .012) / .16, 0, 1)), 1];
    };
  } catch {
    return () => smile;
  }
}

function makePatch(context, feature) {
  const { x, y, width, height } = feature;
  return {
    ...feature,
    source: context.getImageData(x, y, width, height).data,
    output: context.createImageData(width, height),
  };
}

function warpPatch(context, patch, column) {
  const { x, y, width, height, output, source } = patch;
  const pixels = output.data;
  const stride = width * 4;
  for (let col = 0; col < width; col++) {
    const { mapX, mapY } = column(x + col);
    for (let row = 0; row < height; row++) {
      const sx = clamp(mapX ? mapX(y + row) - x : col, 0, width - 1.001);
      const sx0 = Math.floor(sx);
      const fx = sx - sx0;
      const sy = clamp(mapY(y + row) - y, 0, height - 1.001);
      const sy0 = Math.floor(sy);
      const fy = sy - sy0;
      const start = (sy0 * width + sx0) * 4;
      const end = (row * width + col) * 4;
      for (let channel = 0; channel < 3; channel++) {
        const index = start + channel;
        const upper = mix(source[index], source[index + 4], fx);
        const lower = mix(source[index + stride], source[index + stride + 4], fx);
        pixels[end + channel] = mix(upper, lower, fy);
      }
      pixels[end + 3] = 255;
    }
  }
  context.putImageData(output, x, y);
}

function mouthColumn(x, open, width) {
  const distance = x - mouth.center;
  const influence = Math.max(0, 1 - (distance / 43) ** 2) ** 1.4;
  const innerWidth = mix(1, width, influence);
  const sourceX = mouth.center + distance / innerWidth;
  const lowerLip = 250 - Math.min(7, Math.abs(sourceX - mouth.center) * .23);
  const upperLip = 238;
  const jaw = lowerLip + (open > 0 ? 13 : 10) * open * influence;
  const up = upperLip - Math.max(open, 0) * 1.4 * influence;
  return {
    mapX(y) {
      const fade = Math.max(0, 1 - ((y - 248) / 23) ** 2);
      return mix(x, sourceX, fade);
    },
    mapY(y) {
      if (y <= up) return mix(mouth.y, upperLip, (y - mouth.y) / (up - mouth.y));
      if (y <= jaw) return mix(upperLip, lowerLip, (y - up) / (jaw - up));
      const bottom = mouth.y + mouth.height - 1;
      return mix(lowerLip, bottom, (y - jaw) / (bottom - jaw));
    },
  };
}

function drawMouth(context, patch, [open, width]) {
  warpPatch(context, patch, (x) => mouthColumn(x, open, width));
  if (open <= .15) return;

  // Shade the inside of the opening below the upper teeth retained from the photo.
  const edge = mouth.center - 25 * width;
  const farEdge = mouth.center + 24 * width;
  const depth = 17 * open;
  const shadow = context.createLinearGradient(0, 244, 0, 250 + 13 * open);
  shadow.addColorStop(0, "rgba(27, 11, 12, 0)");
  shadow.addColorStop(.34, "rgba(26, 10, 12, .94)");
  shadow.addColorStop(1, "rgba(102, 47, 45, .90)");
  context.fillStyle = shadow;
  context.beginPath();
  context.moveTo(edge, 241);
  context.bezierCurveTo(mouth.center - 15, 247, mouth.center + 11, 251, farEdge, 241);
  context.bezierCurveTo(mouth.center + 15, 251 + depth, mouth.center - 12, 251 + depth, edge, 241);
  context.fill();
}

function eyelidColumn(eye, x, blink) {
  const span = Math.max(0, 1 - ((x - eye.center) / 21) ** 2) ** .68;
  const top = eye.line - 5.4 * span;
  const bottom = eye.line + 5.2 * span;
  const upperLid = mix(top, eye.line + 1.5 * span, blink);
  const lowerLid = mix(bottom, eye.line + 2.1 * span, blink);
  const floor = eye.y + eye.height - 1;
  return {
    mapY(y) {
      if (y <= upperLid) return mix(eye.y, top, (y - eye.y) / (upperLid - eye.y));
      if (y < lowerLid) return mix(top, bottom, (y - upperLid) / (lowerLid - upperLid));
      return mix(bottom, floor, (y - lowerLid) / (floor - lowerLid));
    },
  };
}

export class LivingPortrait {
  constructor(image, canvas) {
    this.context = canvas.getContext("2d");
    this.reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
    this.draw = this.draw.bind(this);
    this.pose = smile;
    if (!this.context) return;
    void image.decode().then(() => {
      const sampler = document.createElement("canvas");
      sampler.width = image.naturalWidth;
      sampler.height = image.naturalHeight;
      const source = sampler.getContext("2d", { willReadFrequently: true });
      source.drawImage(image, 0, 0);
      this.eyes = eyes.map((eye) => makePatch(source, eye));
      this.mouth = makePatch(source, mouth);
      this.queueBlink();
      this.queueFrame();
    }).catch(() => {
      // The still portrait and voice remain usable when the canvas cannot initialize.
    });
  }

  speak(audio, poseAt) {
    this.speech = { audio, poseAt };
    this.queueFrame();
  }

  stopSpeaking() {
    this.speech = undefined;
    this.clearMouth();
  }

  clearMouth() {
    this.context?.clearRect(mouth.x, mouth.y, mouth.width, mouth.height);
    this.pose = smile;
  }

  queueBlink() {
    clearTimeout(this.blinkTimer);
    this.blinkTimer = setTimeout(() => this.blink(), 2800 + Math.random() * 3600);
  }

  blink() {
    if (!this.eyes || this.blinkStart !== undefined) return;
    clearTimeout(this.blinkTimer);
    if (this.reducedMotion.matches) {
      this.queueBlink();
      return;
    }
    this.blinkStart = performance.now();
    this.queueFrame();
  }

  queueFrame() {
    if (this.mouth && !this.frame) this.frame = requestAnimationFrame(this.draw);
  }

  draw(now) {
    this.frame = undefined;
    if (this.speech) {
      const { audio, poseAt } = this.speech;
      const pose = audio.paused || audio.ended || audio.readyState < 3
        ? closed
        : poseAt(audio.currentTime);
      if (Math.abs(pose[0] - this.pose[0]) + Math.abs(pose[1] - this.pose[1]) > .012) {
        this.context.clearRect(mouth.x, mouth.y, mouth.width, mouth.height);
        if (pose !== smile) drawMouth(this.context, this.mouth, pose);
        this.pose = pose;
      }
    }
    if (this.blinkStart !== undefined) {
      const progress = clamp((now - this.blinkStart) / 176, 0, 1);
      const amount = Math.sin(progress * Math.PI) ** 2;
      for (const eye of this.eyes) {
        this.context.clearRect(eye.x, eye.y, eye.width, eye.height);
        if (amount > .01) warpPatch(this.context, eye, (x) => eyelidColumn(eye, x, amount));
      }
      if (progress === 1) {
        this.blinkStart = undefined;
        this.queueBlink();
      }
    }
    if (this.speech || this.blinkStart !== undefined) this.queueFrame();
  }
}

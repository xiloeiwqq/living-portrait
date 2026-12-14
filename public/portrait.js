// Eye positions are measured in the pixels of assets/portrait.png.
const eyes = [
  { x: 392, y: 192, width: 48, height: 30, center: 415, line: 206 },
  { x: 468, y: 191, width: 47, height: 30, center: 493, line: 205 },
];

const mix = (a, b, t) => a + (b - a) * t;
const clamp = (x, min, max) => Math.min(max, Math.max(min, x));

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
    const { mapY } = column(x + col);
    for (let row = 0; row < height; row++) {
      const sy = clamp(mapY(y + row) - y, 0, height - 1.001);
      const sy0 = Math.floor(sy);
      const fy = sy - sy0;
      const start = (sy0 * width + col) * 4;
      const end = (row * width + col) * 4;
      for (let channel = 0; channel < 3; channel++) {
        const index = start + channel;
        pixels[end + channel] = mix(source[index], source[index + stride], fy);
      }
      pixels[end + 3] = 255;
    }
  }
  context.putImageData(output, x, y);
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
    if (!this.context) return;
    void image.decode().then(() => {
      const sampler = document.createElement("canvas");
      sampler.width = image.naturalWidth;
      sampler.height = image.naturalHeight;
      const source = sampler.getContext("2d", { willReadFrequently: true });
      source.drawImage(image, 0, 0);
      this.eyes = eyes.map((eye) => makePatch(source, eye));
      this.queueBlink();
    }).catch(() => {
      // The still portrait and voice remain usable when the canvas cannot initialize.
    });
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
    if (this.eyes && !this.frame) this.frame = requestAnimationFrame(this.draw);
  }

  draw(now) {
    this.frame = undefined;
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
    if (this.blinkStart !== undefined) this.queueFrame();
  }
}

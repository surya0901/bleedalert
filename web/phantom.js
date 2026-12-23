// A made up head, one slice at a time, for the demo. Same recipe as scripts/make_phantoms.py: a skull, a brain
// with some texture, two ventricles and, in three of the four patients, fresh blood at a realistic density.
// It is not a patient, and the model never saw anything like it in training.
(function (root) {
  const SIZE = 512;

  function random(seed) {
    return () => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const normal = (r) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

  function blur(a, sigma) {
    const n = Math.ceil(sigma * 3);
    const k = Array.from({ length: 2 * n + 1 }, (_, i) => Math.exp(-((i - n) ** 2) / (2 * sigma * sigma)));
    const sum = k.reduce((s, v) => s + v, 0);
    const pass = (from, stepIn, stepOut) => {
      const to = new Float32Array(from.length);
      for (let j = 0; j < SIZE; j++)
        for (let i = 0; i < SIZE; i++) {
          let v = 0;
          for (let t = -n; t <= n; t++) v += from[j * stepOut + Math.min(SIZE - 1, Math.max(0, i + t)) * stepIn] * k[t + n];
          to[j * stepOut + i * stepIn] = v / sum;
        }
      return to;
    };
    return pass(pass(a, 1, SIZE), SIZE, 1);
  }

  /**
   * One slice in Hounsfield units. `up` runs from -1 at the bottom of the scan to 1 at the top. The head is widest
   * a little below the middle, and the bleed is thickest at up = 0.
   */
  function slice(kind, up, seed) {
    const r = random(seed);
    const wide = Math.sqrt(1 - (Math.abs(up + 0.1) / 1.9) ** 2);
    const hu = new Float32Array(SIZE * SIZE).fill(-1000);
    const noise = new Float32Array(SIZE * SIZE);
    for (let i = 0; i < noise.length; i++) noise[i] = normal(r);
    let texture = blur(noise, 6);
    const sd = Math.sqrt(texture.reduce((s, v) => s + v * v, 0) / texture.length);
    const room = Math.max(0, 1 - Math.abs(up) * 0.75);
    const blood = Math.max(0, 1 - Math.abs(up) * 1.15);
    for (let j = 0, i = 0; j < SIZE; j++)
      for (let k = 0; k < SIZE; k++, i++) {
        const x = ((k / (SIZE - 1)) * 2 - 1) / wide;
        const y = ((j / (SIZE - 1)) * 2 - 1) / wide;
        const d = Math.hypot(x / 0.72, y / 0.88);
        if (d >= 1) continue;
        if (d >= 0.93) {
          hu[i] = 1500 + 60 * normal(r);
          continue;
        }
        let v = 32 + (4 * texture[i]) / sd + 3 * normal(r);
        if (d < 0.7) v -= 6;
        const vent = [-1, 1].some((s) => ((x - s * 0.1) / 0.07) ** 2 + ((y + 0.05) / (0.25 * room + 1e-6)) ** 2 < 1);
        if (vent) v = 6 + 2 * normal(r);
        if (d > 0.86) v = 15 + 3 * normal(r);
        if (kind === "subdural" && blood && d > 0.93 - 0.13 * blood && Math.abs(Math.atan2(y, x)) < 1.1 * Math.sqrt(blood)) v = 68 + 4 * normal(r);
        if (kind === "intraparenchymal" && blood) {
          const c = Math.hypot(x + 0.3, y - 0.1);
          if (c < 0.2 * Math.sqrt(blood)) v = 22;
          if (c < 0.14 * Math.sqrt(blood)) v = 72 + 4 * normal(r);
        }
        if (kind === "intraventricular" && vent && y > 0.02) v = 65 + 4 * normal(r);
        hu[i] = v;
      }
    const soft = blur(hu, 1.5);
    for (let i = 0; i < soft.length; i++) soft[i] += 2 * normal(r);
    return soft;
  }
  root.Phantom = { SIZE, slice };
})(self);

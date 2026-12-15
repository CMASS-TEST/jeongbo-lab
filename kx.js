/* 브라우저 딥러닝 도우미: 노트북의 keras 흉내 모듈이 TensorFlow.js로 학습·예측할 때 써요.
   파이썬 쪽(nb_shims.py의 keras)이 이 함수들을 그대로(동기식으로) 불러요. */
self.window = self.window || self;
// 처음 한 번: 그래픽 장치(WebGL)가 진짜 하드웨어면 webgl, 소프트웨어로 흉내 내는 컴퓨터면 웹어셈블리(wasm)를 써요.
self.kxConv = async function () {   // wasm은 합성곱 학습을 못 해서, 합성곱 모델이 있으면 webgl(없으면 cpu)로 바꿔요.
  if (tf.getBackend() !== 'wasm') return;
  for (const b of ['webgl', 'cpu']) { try { if (await tf.setBackend(b)) { await tf.ready(); return; } } catch (e) {} }
};
self.kxInit = async function () {
  try { if (tf.wasm) tf.wasm.setWasmPaths(new URL('canvas/lib/', self.location.href).href); } catch (e) {}
  let soft = false;
  try {
    const c = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(1, 1) : document.createElement('canvas');
    const gl = c.getContext('webgl2') || c.getContext('webgl');
    if (!gl) soft = true;
    else { const e = gl.getExtension('WEBGL_debug_renderer_info'); const r = e ? String(gl.getParameter(e.UNMASKED_RENDERER_WEBGL)) : ''; soft = /swiftshader|llvmpipe|software|basic render/i.test(r); }
  } catch (e) { soft = true; }
  const order = soft ? ['wasm', 'webgl', 'cpu'] : ['webgl', 'wasm', 'cpu'];
  for (const b of order) { try { if (await tf.setBackend(b)) { await tf.ready(); break; } } catch (e) {} }
};   // squeezenet.js가 window.SQZ에 가중치를 넣어요
(function () {
  const D = {};           // 데이터 보관: key -> {a: Float32Array, s: shape}
  const M = {};           // 모델 보관: id -> {m, opt, loss, acc}
  let seq = 0, seed = null;
  // 같은 씨앗이면 같은 순서로 섞이도록 하는 간단한 난수
  function rng(s) { let t = s >>> 0; return () => { t += 0x6D2B79F5; let r = Math.imul(t ^ t >>> 15, 1 | t); r ^= r + Math.imul(r ^ r >>> 7, 61 | r); return ((r ^ r >>> 14) >>> 0) / 4294967296; }; }
  const prod = (s) => s.reduce((a, b) => a * b, 1);
  function act(a) { return a == null ? 'linear' : String(a); }
  function init(i) { return seed == null ? undefined : tf.initializers.glorotUniform({ seed: seed * 1000 + i }); }
  function make(L, i) {
    const o = {};
    if (L.input_shape) o.inputShape = L.input_shape;
    const k = init(i);
    switch (L.cls) {
      case 'Dense': return tf.layers.dense({ ...o, units: L.units, activation: act(L.activation), kernelInitializer: k, name: L.name });
      case 'Conv2D': return tf.layers.conv2d({ ...o, filters: L.filters, kernelSize: L.kernel_size, strides: L.strides || 1, padding: L.padding || 'valid', activation: act(L.activation), kernelInitializer: k, name: L.name });
      case 'MaxPooling2D': return tf.layers.maxPooling2d({ ...o, poolSize: L.pool_size, strides: L.strides || L.pool_size, padding: L.padding || 'valid', name: L.name });
      case 'AveragePooling2D': return tf.layers.averagePooling2d({ ...o, poolSize: L.pool_size, strides: L.strides || L.pool_size, name: L.name });
      case 'Flatten': return tf.layers.flatten({ ...o, name: L.name });
      case 'Dropout': return tf.layers.dropout({ ...o, rate: L.rate, seed: seed == null ? undefined : seed + i, name: L.name });
      case 'Activation': return tf.layers.activation({ ...o, activation: act(L.activation), name: L.name });
      case 'Reshape': return tf.layers.reshape({ ...o, targetShape: L.target_shape, name: L.name });
    }
    throw new Error('지원하지 않는 층이에요: ' + L.cls);
  }
  function lossFn(kind, y, p) {
    switch (kind) {
      case 'categorical_crossentropy': return tf.metrics.categoricalCrossentropy(y, p).mean();
      case 'sparse_categorical_crossentropy': return tf.metrics.categoricalCrossentropy(tf.oneHot(y.toInt().flatten(), p.shape[p.shape.length - 1]), p).mean();
      case 'binary_crossentropy': return tf.metrics.binaryCrossentropy(y.reshape(p.shape), p).mean();
      case 'mse': case 'mean_squared_error': return tf.losses.meanSquaredError(y.reshape(p.shape), p);
      case 'mae': case 'mean_absolute_error': return tf.losses.absoluteDifference(y.reshape(p.shape), p);
    }
    throw new Error('지원하지 않는 손실 함수예요: ' + kind);
  }
  function accSum(kind, y, p) {   // 맞힌 개수(텐서)
    if (kind === 'binary_crossentropy') return p.greater(0.5).toFloat().reshape([-1]).equal(y.reshape([-1])).toFloat().sum();
    if (kind === 'sparse_categorical_crossentropy') return p.argMax(-1).equal(y.toInt().reshape([-1])).toFloat().sum();
    if (kind === 'categorical_crossentropy') return p.argMax(-1).equal(y.argMax(-1)).toFloat().sum();
    return tf.scalar(0);
  }
  function rows(key, idx, from, to) {   // idx[from..to) 행을 모아 텐서로
    const d = D[key], f = prod(d.s.slice(1)), n = to - from, b = new Float32Array(n * f);
    for (let i = 0; i < n; i++) { const r = idx ? idx[from + i] : from + i; b.set(d.a.subarray(r * f, (r + 1) * f), i * f); }
    return tf.tensor(b, [n, ...d.s.slice(1)]);
  }
  function optim(name, lr) {
    switch (name) {
      case 'adam': return tf.train.adam(lr || 0.001, 0.9, 0.999, 1e-7);
      case 'sgd': return tf.train.sgd(lr || 0.01);
      case 'adagrad': return tf.train.adagrad(lr || 0.001);
      default: return tf.train.rmsprop(lr || 0.001, 0.9, 0, 1e-7);
    }
  }
  function evalOn(o, xk, yk, bs) {
    const n = D[xk].s[0]; let ls = 0, ac = 0;
    for (let i = 0; i < n; i += bs) {
      const j = Math.min(n, i + bs);
      const r = tf.tidy(() => { const x = rows(xk, null, i, j), y = rows(yk, null, i, j), p = o.m.apply(x, { training: false }); return [lossFn(o.loss, y, p).mul(j - i), accSum(o.loss, y, p)]; });
      ls += r[0].dataSync()[0]; ac += r[1].dataSync()[0]; r.forEach(t => t.dispose());
    }
    return [ls / n, ac / n];
  }
  self.KX = {
    backend() { return tf.getBackend(); },
    seed(s) { seed = s == null ? null : Number(s); },
    put(key, u8, shapeJson) {   // 파이썬에서 받은 바이트를 Float32Array로
      const s = JSON.parse(shapeJson), n = prod(s);
      const a = new Float32Array(n);
      new Uint8Array(a.buffer).set(u8.subarray ? u8 : new Uint8Array(u8));
      D[key] = { a, s };
    },
    begin(key, shapeJson) { const s = JSON.parse(shapeJson); D[key] = { a: new Float32Array(prod(s)), s, o: 0 }; },
    chunk(key, u8) { const d = D[key]; new Uint8Array(d.a.buffer, d.o * 4, u8.length).set(u8); d.o += u8.length / 4; },
    has(key) { return !!D[key]; },
    free(key) { delete D[key]; },
    build(specJson) {
      const L = JSON.parse(specJson), m = tf.sequential();
      L.forEach((l, i) => m.add(make(l, i)));
      const id = ++seq; M[id] = { m, opt: null, loss: null, metrics: [] }; return id;
    },
    summary(id) {
      const m = M[id].m;
      return JSON.stringify(m.layers.map(l => [l.name, l.getClassName(), l.outputShape, l.countParams()]));
    },
    compile(id, loss, opt, lr, metricsJson) { const o = M[id]; o.loss = loss; o.opt = optim(opt, lr); o.metrics = JSON.parse(metricsJson || '[]'); },
    fit(id, xk, yk, epochs, bs, shuffle, steps, vx, vy) {
      const o = M[id], n = D[xk].s[0], R = seed == null ? Math.random : rng(seed + 7);
      if (!o.opt) o.opt = optim('rmsprop');
      const H = { loss: [], accuracy: [], val_loss: [], val_accuracy: [], time: [] };
      const per = steps ? steps * bs : n;
      let idx = Array.from({ length: n }, (_, i) => i), pos = n;
      for (let ep = 0; ep < epochs; ep++) {
        const t0 = Date.now();
        let lsum = tf.scalar(0), asum = tf.scalar(0), seen = 0;
        while (seen < per) {
          if (pos >= n) {   // 한 바퀴를 다 돌면 새로 섞기
            if (shuffle) for (let i = n - 1; i > 0; i--) { const j = Math.floor(R() * (i + 1)); const t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
            pos = 0;
          }
          const b = Math.min(bs, n - pos, per - seen);
          const x = rows(xk, idx, pos, pos + b), y = rows(yk, idx, pos, pos + b);
          let pk = null;
          const l = o.opt.minimize(() => { const p = o.m.apply(x, { training: true }); pk = tf.keep(p); return lossFn(o.loss, y, p); }, true);
          const a2 = accSum(o.loss, y, pk);
          const nl = lsum.add(l.mul(b)), na = asum.add(a2);
          [lsum, asum, l, a2, pk, x, y].forEach(t => t.dispose()); lsum = nl; asum = na;
          pos += b; seen += b;
        }
        H.loss.push(lsum.dataSync()[0] / seen); H.accuracy.push(asum.dataSync()[0] / seen); lsum.dispose(); asum.dispose();
        if (vx) { const [vl, va] = evalOn(o, vx, vy, 1000); H.val_loss.push(vl); H.val_accuracy.push(va); }
        H.time.push(Date.now() - t0);
      }
      return JSON.stringify(H);
    },
    evaluate(id, xk, yk, bs) { return JSON.stringify(evalOn(M[id], xk, yk, Math.max(bs || 0, 1000))); },
    predict(id, xk, bs) {
      const o = M[id], n = D[xk].s[0], parts = []; let tot = 0;
      for (let i = 0; i < n; i += 1000) {
        const j = Math.min(n, i + 1000);
        const p = tf.tidy(() => o.m.apply(rows(xk, null, i, j), { training: false }));
        const d = p.dataSync(); parts.push(d.slice()); tot += d.length; p.dispose();
      }
      const out = new Float32Array(tot); let k = 0; for (const p of parts) { out.set(p, k); k += p.length; }
      return out;
    },
    outShape(id) { return JSON.stringify(M[id].m.outputs[0].shape); },
    weights(id) { return JSON.stringify(M[id].m.layers.map(l => l.getWeights().map(w => w.shape))); },
    getWeights(id, li) { return M[id].m.layers[li].getWeights().map(w => w.dataSync().slice()); },
    clear() { for (const k in D) delete D[k]; for (const id in M) { try { M[id].m.dispose(); } catch (e) {} delete M[id]; } },
    drop(id) { try { M[id].m.dispose(); } catch (e) {} delete M[id]; }
  };

  // ---- 미리 학습된 이미지 분류 모델(SqueezeNet, 이미지넷 1000종) ----
  const NETMAN = [['conv1',[3,3,3,64]],...[2,3,4,5,6,7,8,9].flatMap(i=>{const q=[16,16,32,32,48,48,64,64][i-2],e=[64,64,128,128,192,192,256,256][i-2],inC=[64,128,128,256,256,384,384,512][i-2];return[[`fire${i}/squeeze1x1`,[1,1,inC,q]],[`fire${i}/expand1x1`,[1,1,q,e]],[`fire${i}/expand3x3`,[3,3,q,e]]]}),['conv10',[1,1,512,1000]]];
  let NET = null;
  function sqzLoad() {
    if (NET) return;
    if (!self.SQZ) throw new Error('이미지 분류 모델 파일이 준비되지 않았어요.');
    const bs = atob(self.SQZ), u8 = new Uint8Array(bs.length);
    for (let i = 0; i < bs.length; i++) u8[i] = bs.charCodeAt(i);
    self.SQZ = null;
    const f = new Float32Array(u8.buffer); let o = 0; NET = {};
    for (const [nm, sh] of NETMAN) { const nk = sh.reduce((a, b) => a * b, 1), nb = sh[3]; NET[nm] = { k: tf.tensor4d(f.slice(o, o + nk), sh), b: tf.tensor1d(f.slice(o + nk, o + nk + nb)) }; o += nk + nb; }
  }
  function sqzRun(x) {   // x: [n,227,227,3] BGR(평균을 뺀 0~255)
    const N = NET, cv = (x, nm, s = 1, pad = 'same') => tf.add(tf.conv2d(x, N[nm].k, s, pad), N[nm].b),
      fire = (x, i) => { const s = tf.relu(cv(x, `fire${i}/squeeze1x1`)); return tf.concat([tf.relu(cv(s, `fire${i}/expand1x1`)), tf.relu(cv(s, `fire${i}/expand3x3`))], 3); };
    x = tf.relu(cv(x, 'conv1', 2)); x = tf.maxPool(x, 3, 2, 'valid'); x = fire(x, 2); x = fire(x, 3); x = tf.maxPool(x, 3, 2, 'valid'); x = fire(x, 4); x = fire(x, 5); x = tf.maxPool(x, 3, 2, 'valid');
    for (const i of [6, 7, 8, 9]) x = fire(x, i);
    x = tf.relu(cv(x, 'conv10', 1, 'valid'));
    return tf.softmax(tf.mean(x, [1, 2]));
  }
  self.KX.sqzPredict = function (key) {   // key: 파이썬이 보낸 [n,h,w,3] 이미지(-1~1, 인셉션 전처리)
    sqzLoad();
    const d = D[key], n = d.s[0], out = new Float32Array(n * 1000);
    for (let i = 0; i < n; i++) {
      const p = tf.tidy(() => {
        let x = rows(key, null, i, i + 1);                       // [1,h,w,3] RGB -1~1
        x = x.add(1).mul(127.5);                                  // 0~255
        x = tf.image.resizeBilinear(x, [227, 227]);
        const [r, g, b] = tf.split(x, 3, 3);
        x = tf.concat([b.sub(104.006), g.sub(116.669), r.sub(122.679)], 3);
        return sqzRun(x);
      });
      out.set(p.dataSync(), i * 1000); p.dispose();
    }
    return out;
  };
})();

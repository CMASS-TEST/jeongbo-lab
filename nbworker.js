/* 파이썬 노트북 작업자: 오래 걸리는 셀을 돌려도 화면이 멈추지 않도록 따로 실행해요. */
let py = null;
const SP = '/lib/python3.12/site-packages';
function b64ToBytes(t) { const s = atob(t); const b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i); return b; }
async function gunzip(t) { const st = new Blob([b64ToBytes(t)]).stream().pipeThrough(new DecompressionStream('gzip')); return new Uint8Array(await new Response(st).arrayBuffer()); }
async function txt(u) { const r = await fetch(u); if (!r.ok) throw new Error('내려받지 못했어요: ' + u.split('/').pop()); return r.text(); }
self.onmessage = async (e) => {
  const { id, op, a } = e.data;
  const prog = (m) => postMessage({ id, prog: m });
  try {
    let r = null;
    if (op === 'init') {
      importScripts(a.base + 'pyodide.js');
      prog('파이썬 준비 중… (처음 한 번 약 14MB)');
      const std = b64ToBytes(await txt(a.base + 'python_stdlib.txt'));
      py = await loadPyodide({ indexURL: a.base, stdLibURL: URL.createObjectURL(new Blob([std], { type: 'application/zip' })) });
      let i = 0;
      for (const w of a.wheels) {
        prog(`데이터 분석 도구 내려받는 중… (${++i}/${a.wheels.length}) 처음 한 번 약 20MB`);
        py.unpackArchive(b64ToBytes(await txt(a.base + 'pkgs/' + w + '.txt')), 'wheel', { extractDir: SP });
      }
      prog('한글 글꼴 준비 중…'); py.FS.mkdirTree('/tmp/nbfonts');
      for (const f of a.fonts) py.FS.writeFile(`/tmp/nbfonts/${f}.ttf`, b64ToBytes(await txt(a.base + 'pkgs/' + f + '.ttf.txt')));
      prog('파이썬 노트북 준비 중…');
      py.runPython(a.code); py.globals.get('_nb_shims')(a.shims);
      r = true;
    } else if (op === 'extra') {
      for (const [w, label] of a.items) {
        prog(label + ' 내려받는 중… (처음 한 번만)');
        if (w[0] === '~') { const [f, dst] = w.slice(1).split('>'); py.FS.mkdirTree(dst.replace(/\/[^/]*$/, '')); py.FS.writeFile(dst, b64ToBytes(await txt(a.base + 'pkgs/' + f + '.ttf.txt'))); continue; }
        if (w[0] === '!') { py.runPython(w.slice(1)); continue; }
        if (w[0] === '&') { await self[w.slice(1)](); continue; }
        if (w[0] === '^') { importScripts(new URL(w.slice(1), a.base + '../').href); continue; }
        if (w[0] === '=') { const [f, dst] = w.slice(1).split('>'); py.FS.mkdirTree(dst.replace(/\/[^/]*$/, '')); py.FS.writeFile(dst, await gunzip(await txt(a.ds + f + '.gz.txt'))); continue; }
        const [f, dir, lib] = w.split('>');
        const b = b64ToBytes(await txt(a.base + 'pkgs/' + f + '.txt'));
        if (dir) { py.FS.mkdirTree(dir); py.unpackArchive(b, 'zip', { extractDir: dir }); if (lib) await py._api.loadDynlib(dir + '/' + lib, true); }
        else py.unpackArchive(b, 'wheel', { extractDir: SP });
      }
      py.runPython('import importlib; importlib.invalidate_caches()');
      r = true;
    } else if (op === 'call') {
      r = py.globals.get(a.fn)(...a.args);
    }
    postMessage({ id, r });
  } catch (err) {
    postMessage({ id, err: String(err && err.message || err) });
  }
};

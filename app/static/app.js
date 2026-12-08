(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const { mergeChunks, encodeWav, peakAndRms } = window.NTWav;

  const TARGET_S = 5;   // recording auto-stops here (ring is full)
  const MIN_S = 3;      // earliest the user may stop
  const COUNTDOWN = 3;

  const views = ['intro', 'record', 'review', 'loading', 'result', 'error'];
  const stepOf = { intro: 1, record: 2, review: 2, loading: 2, error: 2, result: 3 };

  const st = {
    sex: null,
    blob: null,          // audio to upload (WAV blob from recorder, or user file)
    playUrl: null,
    rec: null,           // live recorder resources
    timers: [],
  };

  /* ---------- navigation ---------- */
  function show(name) {
    views.forEach((v) => $('view-' + v).classList.toggle('active', v === name));
    const s = stepOf[name];
    document.body.dataset.view = name; // header swaps landing nav <-> progress stepper
    document.querySelectorAll('.stepper li').forEach((li) => {
      const n = +li.dataset.s;
      li.classList.toggle('on', n === s);
      li.classList.toggle('done', n < s);
    });
    window.scrollTo({ top: 0, behavior: 'smooth' });
    const h = $('view-' + name).querySelector('h1, h2');
    if (h) { h.setAttribute('tabindex', '-1'); h.focus({ preventScroll: true }); }
  }

  function showError(msg, title) {
    $('err-title').textContent = title || "We couldn't use that recording";
    $('err-msg').textContent = msg;
    show('error');
  }

  /* ---------- sex selection ---------- */
  document.querySelectorAll('input[name="sex"]').forEach((r) =>
    r.addEventListener('change', () => {
      st.sex = r.value;
      $('btn-record').disabled = false;
      $('rec-status').textContent = 'Press the button when you are ready';
      $('sex-hint').textContent = 'Great. You can start whenever you like.';
      $('sex-hint').style.color = '';
      // On narrow screens the recorder sits below this card: bring it into view.
      if (window.matchMedia('(max-width: 860px)').matches) {
        setTimeout(() => document.querySelector('.recorder').scrollIntoView({ behavior: 'smooth', block: 'center' }), 150);
      }
    })
  );

  function needSex() {
    $('sex-hint').textContent = 'Please choose your voice pitch first.';
    $('sex-hint').style.color = 'var(--high)';
    $('sex-group').scrollIntoView({ behavior: 'smooth', block: 'center' });
    const first = document.querySelector('input[name="sex"]');
    if (first) first.focus();
  }

  /* ---------- recording ---------- */
  const recBtn = $('btn-record');
  const ringFg = $('ring-fg');
  const canvas = $('wave');
  const g2d = canvas.getContext('2d');

  function setRing(frac) { ringFg.style.strokeDashoffset = String(100 - 100 * Math.min(1, Math.max(0, frac))); }
  function resetRecorderUI() {
    recBtn.classList.remove('recording', 'counting');
    recBtn.innerHTML = '<span class="rec-ico" id="rec-ico"></span>';
    recBtn.setAttribute('aria-label', 'Start recording');
    recBtn.disabled = !st.sex;
    setRing(0);
    $('rec-time').textContent = '0.0 s';
    $('level-fill').style.width = '0';
    g2d.clearRect(0, 0, canvas.width, canvas.height);
    $('rec-status').textContent = st.sex ? 'Press the button when you are ready' : 'Choose your voice pitch to begin';
  }

  function clearTimers() { st.timers.forEach((t) => { clearTimeout(t); clearInterval(t); }); st.timers = []; }

  async function startFlow() {
    if (!st.sex) { needSex(); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.AudioContext) {
      showError('Your browser cannot record audio here. Please use a recent Chrome, Edge, Safari or Firefox, or upload a file instead.', 'Recording not supported');
      return;
    }
    recBtn.disabled = true;
    let stream;
    try {
      // Turn off browser "voice enhancement": it would smooth away the very wobbles we measure.
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
    } catch (e) {
      recBtn.disabled = false;
      const blocked = e && (e.name === 'NotAllowedError' || e.name === 'SecurityError');
      const none = e && (e.name === 'NotFoundError' || e.name === 'OverconstrainedError');
      showError(
        blocked ? 'Microphone access is blocked. Allow the microphone in your browser’s address bar, then try again.'
          : none ? 'We couldn’t find a microphone. Plug one in or check your device settings.'
            : 'We couldn’t start the microphone. Please try again.',
        'Microphone problem'
      );
      return;
    }

    const ctx = new AudioContext();
    try {
      await ctx.audioWorklet.addModule('/static/recorder-worklet.js');
    } catch (e) {
      stream.getTracks().forEach((t) => t.stop());
      ctx.close();
      showError('Your browser could not start the recorder. Please try another browser or upload a file.', 'Recording not supported');
      return;
    }
    const src = ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(ctx, 'pcm-recorder');
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    const mute = ctx.createGain();
    mute.gain.value = 0;                 // keep the worklet pulled without playing the mic back
    src.connect(analyser);
    src.connect(node);
    node.connect(mute).connect(ctx.destination);

    const chunks = [];
    let capturing = false;
    node.port.onmessage = (e) => { if (capturing) chunks.push(e.data); };
    st.rec = { stream, ctx, node, analyser, chunks, raf: 0 };

    // live meter + waveform
    const buf = new Float32Array(analyser.fftSize);
    const draw = () => {
      analyser.getFloatTimeDomainData(buf);
      const { rms } = peakAndRms(buf);
      const lvl = Math.min(100, rms * 500);
      const fill = $('level-fill');
      fill.style.width = lvl + '%';
      fill.style.background = lvl > 92 ? 'var(--high)' : lvl < 4 ? 'var(--mod)' : 'var(--low)';
      const w = canvas.width, h = canvas.height;
      g2d.clearRect(0, 0, w, h);
      g2d.lineWidth = 2.5; g2d.lineCap = 'round';
      g2d.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--primary').trim() || '#0e7c86';
      g2d.beginPath();
      for (let i = 0; i < buf.length; i++) {
        const x = (i / (buf.length - 1)) * w, y = h / 2 + buf[i] * h * 2.2;
        i ? g2d.lineTo(x, y) : g2d.moveTo(x, y);
      }
      g2d.stroke();
      st.rec.raf = requestAnimationFrame(draw);
    };
    draw();

    // 3-2-1
    recBtn.classList.add('counting');
    recBtn.disabled = true;
    let n = COUNTDOWN;
    const tick = () => {
      if (!st.rec) return;
      if (n > 0) {
        if (n === 1) capturing = true; // keep the last second of silence as a room-noise reference
        recBtn.textContent = String(n);
        $('rec-status').textContent = n === COUNTDOWN ? 'Take a normal breath…' : 'Get ready…';
        n -= 1;
        st.timers.push(setTimeout(tick, 1000));
      } else {
        beginCapture();
      }
    };
    const beginCapture = () => {
      capturing = true;
      recBtn.classList.remove('counting');
      recBtn.classList.add('recording');
      recBtn.innerHTML = '<span class="rec-ico"></span>';
      recBtn.setAttribute('aria-label', 'Stop recording');
      recBtn.disabled = true; // enabled after MIN_S
      $('rec-status').textContent = 'Say “aaah” now, steady and smooth';
      const t0 = performance.now();
      const iv = setInterval(() => {
        const t = (performance.now() - t0) / 1000;
        setRing(t / TARGET_S);
        $('rec-time').textContent = Math.min(t, TARGET_S).toFixed(1) + ' s';
        if (t >= MIN_S && recBtn.disabled) {
          recBtn.disabled = false;
          $('rec-status').textContent = 'Keep going until the ring is full';
        }
        if (t >= TARGET_S) finish();
      }, 80);
      st.timers.push(iv);
    };
    tick();
  }

  function teardown() {
    clearTimers();
    const r = st.rec;
    if (!r) return null;
    cancelAnimationFrame(r.raf);
    r.node.port.onmessage = null;
    r.stream.getTracks().forEach((t) => t.stop());
    const sr = r.ctx.sampleRate;
    r.ctx.close();
    st.rec = null;
    return { samples: mergeChunks(r.chunks), sr };
  }

  function finish() {
    const out = teardown();
    if (!out) return;
    resetRecorderUI();
    if (out.samples.length < out.sr * 2.5) {
      showError('That was too short. Hold the “aaah” until the ring is full.', 'Recording too short');
      return;
    }
    setBlob(new Blob([encodeWav(out.samples, out.sr)], { type: 'audio/wav' }), peakAndRms(out.samples));
  }

  recBtn.addEventListener('click', () => {
    if (st.rec) { if (!recBtn.disabled) finish(); return; }
    startFlow();
  });

  /* ---------- review ---------- */
  function setBlob(blob, levels) {
    st.blob = blob;
    if (st.playUrl) URL.revokeObjectURL(st.playUrl);
    st.playUrl = URL.createObjectURL(blob);
    $('player').src = st.playUrl;
    const notes = [];
    if (levels) {
      if (levels.peak < 0.02) notes.push('This recording is very quiet. Try holding the phone a little closer.');
      if (levels.peak > 0.99) notes.push('The sound was loud enough to distort. Try holding the phone a little further away.');
    }
    const ul = $('review-notes');
    ul.innerHTML = '';
    notes.forEach((t) => { const li = document.createElement('li'); li.textContent = t; ul.appendChild(li); });
    show('review');
  }

  /* ---------- upload ---------- */
  $('btn-upload').addEventListener('click', () => { if (!st.sex) return needSex(); $('file-input').click(); });
  $('btn-upload-intro').addEventListener('click', () => { show('record'); needSex(); });
  $('file-input').addEventListener('change', (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (!f) return;
    // Hosting limits request bodies to ~4.5 MB; a few seconds of audio is far smaller than that.
    if (f.size > 4 * 1024 * 1024) { showError('That file is too large. Please use a recording under 4 MB (a few seconds of audio is plenty).', 'File too large'); return; }
    setBlob(f, null);
  });

  /* ---------- analyse ---------- */
  const loadingMsgs = ['Finding the steady part of your voice', 'Measuring pitch and loudness steadiness', 'Checking voice clarity', 'Comparing with reference recordings'];

  async function analyse() {
    if (!st.blob) return;
    show('loading');
    let i = 0;
    $('loading-msg').textContent = loadingMsgs[0];
    const iv = setInterval(() => { i = (i + 1) % loadingMsgs.length; $('loading-msg').textContent = loadingMsgs[i]; }, 1400);
    const t0 = performance.now();
    try {
      const fd = new FormData();
      fd.append('audio', st.blob, st.blob.name || 'recording.wav');
      fd.append('sex', st.sex);
      const resp = await fetch('/api/analyze', { method: 'POST', body: fd });
      let data;
      try { data = await resp.json(); } catch (_) { data = null; }
      const wait = Math.max(0, 1500 - (performance.now() - t0)); // avoid a jarring flash
      await new Promise((r) => setTimeout(r, wait));
      if (!data || !data.ok) { showError((data && data.error) || 'Something went wrong. Please try again.'); return; }
      renderResult(data);
    } catch (e) {
      showError('We couldn’t reach the NeuroTone server. Check that it is running and try again.', 'Connection problem');
    } finally {
      clearInterval(iv);
    }
  }

  /* ---------- result ---------- */
  function pinPosition(score, t) {
    // Tiers are drawn as three equal zones; place the pin proportionally inside its own zone.
    if (score < t.low) return (score / t.low) / 3;
    if (score < t.high) return 1 / 3 + ((score - t.low) / (t.high - t.low)) / 3;
    return 2 / 3 + ((score - t.high) / (1 - t.high)) / 3;
  }

  function renderResult(d) {
    $('res-hero').dataset.tier = d.tier;
    $('res-badge').textContent = d.tier_label;
    $('res-title').textContent = d.headline;
    $('res-summary').textContent = d.summary;
    const pct = Math.round(d.score * 100);
    $('res-score').textContent = 'Model score: ' + pct + '%. This shows how closely your voice pattern matches the Parkinson’s reference group in our small training set. It is not the chance that you have Parkinson’s.';
    $('meter').setAttribute('aria-label', 'Result zone: ' + d.tier_label + '. Model score ' + pct + ' percent.');
    const pin = $('meter-pin');
    pin.style.left = '0%';
    requestAnimationFrame(() => requestAnimationFrame(() => { pin.style.left = (pinPosition(d.score, d.thresholds) * 100).toFixed(1) + '%'; }));

    const steps = $('res-steps'); steps.innerHTML = '';
    d.next_steps.forEach((t) => { const li = document.createElement('li'); li.textContent = t; steps.appendChild(li); });

    const w = $('res-warnings'); w.innerHTML = '';
    d.warnings.forEach((t) => { const li = document.createElement('li'); li.textContent = t; w.appendChild(li); });
    $('warn-card').hidden = d.warnings.length === 0;

    $('res-seconds').textContent = d.analysed_seconds.toFixed(1);
    const m = d.measures;
    const items = [
      [m.pitch_hz.toFixed(0), 'Hz', 'Average pitch', 'How high or low your voice is.'],
      [m.jitter_pct.toFixed(2), '%', 'Pitch steadiness (jitter)', 'Tiny wobbles in pitch between vibrations. Lower means steadier.'],
      [m.shimmer_pct.toFixed(1), '%', 'Loudness steadiness (shimmer)', 'Tiny wobbles in volume between vibrations. Lower means steadier.'],
      [m.hnr_db.toFixed(1), 'dB', 'Voice clarity', 'Clean tone versus breathiness or noise. Higher means clearer.'],
    ];
    const grid = $('res-measures'); grid.innerHTML = '';
    items.forEach(([v, u, k, desc]) => {
      const el = document.createElement('div'); el.className = 'measure';
      const val = document.createElement('div'); val.className = 'v'; val.textContent = v;
      const unit = document.createElement('small'); unit.textContent = u; val.appendChild(unit);
      const key = document.createElement('div'); key.className = 'k'; key.textContent = k;
      const ds = document.createElement('div'); ds.className = 'd'; ds.textContent = desc;
      el.append(val, key, ds); grid.appendChild(el);
    });
    show('result');
  }

  /* ---------- wiring ---------- */
  document.querySelectorAll('.js-start').forEach((b) => b.addEventListener('click', () => { resetRecorderUI(); show('record'); }));
  // In-page links (#how, #faq, ...) point at landing sections; from any other screen, go back to the landing page first.
  document.querySelectorAll('a[href^="#"]').forEach((a) => a.addEventListener('click', (e) => {
    const target = document.getElementById(a.getAttribute('href').slice(1));
    if (!target || !$('view-intro').contains(target)) return;
    e.preventDefault();
    if (!$('view-intro').classList.contains('active')) { teardown(); show('intro'); }
    setTimeout(() => target.scrollIntoView({ behavior: 'smooth', block: 'start' }), 30);
    if (target.tagName === 'DETAILS') target.open = true;
  }));
  $('btn-analyze').addEventListener('click', analyse);
  $('btn-redo').addEventListener('click', () => { resetRecorderUI(); show('record'); });
  $('btn-again').addEventListener('click', () => { resetRecorderUI(); show('record'); });
  $('btn-err-retry').addEventListener('click', () => { teardown(); resetRecorderUI(); show('record'); });
  $('btn-print').addEventListener('click', () => window.print());
  window.addEventListener('pagehide', teardown);
})();

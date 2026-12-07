// Captures raw PCM (no lossy compression, which would distort jitter/shimmer) and posts it to the page.
class PcmRecorder extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch && ch.length) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor('pcm-recorder', PcmRecorder);

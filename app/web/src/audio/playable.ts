/**
 * Turns a MediaRecorder clip into something every browser can play back with a correct length.
 *
 * Chrome's WebM clips carry no duration, so a plain <audio> element can show 0:00 / 0:00 and a
 * disabled play button. Decoding the clip and re-encoding it as a small PCM WAV gives the
 * player an exact duration. The original blob is still what gets uploaded.
 */

export interface Playable {
  url: string;
  durationS: number;
}

const BYTES_PER_SAMPLE = 2;
const WAV_HEADER_BYTES = 44;

function writeText(view: DataView, offset: number, text: string): void {
  for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
}

/** Encodes mono samples in [-1, 1] as a 16-bit PCM WAV file. */
export function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const dataBytes = samples.length * BYTES_PER_SAMPLE;
  const view = new DataView(new ArrayBuffer(WAV_HEADER_BYTES + dataBytes));

  writeText(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeText(view, 8, "WAVE");
  writeText(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * BYTES_PER_SAMPLE, true);
  view.setUint16(32, BYTES_PER_SAMPLE, true);
  view.setUint16(34, 16, true);
  writeText(view, 36, "data");
  view.setUint32(40, dataBytes, true);

  samples.forEach((sample, i) => {
    const clamped = Math.max(-1, Math.min(1, sample));
    view.setInt16(WAV_HEADER_BYTES + i * BYTES_PER_SAMPLE, Math.round(clamped * 0x7fff), true);
  });

  return new Blob([view], { type: "audio/wav" });
}

function mixToMono(buffer: AudioBuffer): Float32Array {
  const mono = new Float32Array(buffer.length);
  for (let channel = 0; channel < buffer.numberOfChannels; channel += 1) {
    const data = buffer.getChannelData(channel);
    for (let i = 0; i < data.length; i += 1) mono[i] += data[i] / buffer.numberOfChannels;
  }
  return mono;
}

type AudioContextConstructor = typeof AudioContext;

function audioContextConstructor(): AudioContextConstructor | undefined {
  const scope = window as unknown as {
    AudioContext?: AudioContextConstructor;
    webkitAudioContext?: AudioContextConstructor;
  };
  return scope.AudioContext ?? scope.webkitAudioContext;
}

/** Decodes the clip and returns a URL of a WAV copy plus its true length. Rejects if the browser cannot decode it. */
export async function toPlayable(blob: Blob): Promise<Playable> {
  const Context = audioContextConstructor();
  if (!Context) throw new Error("This browser has no Web Audio support.");

  const context = new Context();
  try {
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    const wav = encodeWav(mixToMono(decoded), decoded.sampleRate);
    return { url: URL.createObjectURL(wav), durationS: decoded.duration };
  } finally {
    void context.close();
  }
}

export interface DecodedAudio {
  samples: Float32Array;
  sampleRate: number;
  durationS: number;
}

/** Decodes a clip to mono samples (for drawing a waveform). Rejects if the browser cannot decode it. */
export async function decodeMono(blob: Blob): Promise<DecodedAudio> {
  const Context = audioContextConstructor();
  if (!Context) throw new Error("This browser has no Web Audio support.");
  const context = new Context();
  try {
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    return { samples: mixToMono(decoded), sampleRate: decoded.sampleRate, durationS: decoded.duration };
  } finally {
    void context.close();
  }
}

/** The loudest absolute sample in each of `buckets` equal slices, scaled so the loudest slice is 1. */
export function peaks(samples: Float32Array, buckets: number): number[] {
  if (samples.length === 0 || buckets <= 0) return [];
  const size = samples.length / buckets;
  const out: number[] = [];
  for (let b = 0; b < buckets; b += 1) {
    let max = 0;
    const end = Math.min(samples.length, Math.floor((b + 1) * size));
    for (let i = Math.floor(b * size); i < end; i += 1) max = Math.max(max, Math.abs(samples[i]));
    out.push(max);
  }
  const top = Math.max(...out);
  return top > 0 ? out.map((v) => v / top) : out;
}

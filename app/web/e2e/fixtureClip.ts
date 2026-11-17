import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";

export const FAKE_MICROPHONE_CLIP = resolve(import.meta.dirname, ".generated", "microphone.wav");

const SAMPLE_RATE = 16_000;
const SECONDS = 4;
const TONE_HZ = 220;

/** Writes a 16-bit mono WAV tone. It is a stand-in signal, not speech. */
export function writeFixtureClip(path: string = FAKE_MICROPHONE_CLIP): void {
  const frames = SAMPLE_RATE * SECONDS;
  const buffer = Buffer.alloc(44 + frames * 2);
  buffer.write("RIFF", 0);
  buffer.writeUInt32LE(36 + frames * 2, 4);
  buffer.write("WAVEfmt ", 8);
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20);
  buffer.writeUInt16LE(1, 22);
  buffer.writeUInt32LE(SAMPLE_RATE, 24);
  buffer.writeUInt32LE(SAMPLE_RATE * 2, 28);
  buffer.writeUInt16LE(2, 32);
  buffer.writeUInt16LE(16, 34);
  buffer.write("data", 36);
  buffer.writeUInt32LE(frames * 2, 40);
  for (let i = 0; i < frames; i++) {
    buffer.writeInt16LE(Math.round(Math.sin((2 * Math.PI * TONE_HZ * i) / SAMPLE_RATE) * 12_000), 44 + i * 2);
  }
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, buffer);
}

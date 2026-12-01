import type { Assessment } from "../api/types";

export const SAMPLE_ASSESSMENT: Assessment = {
  prompt_id: "p01",
  duration_s: 3.9,
  sentence: { accuracy: 8.7, fluency: 8.6, prosodic: 8.4, total: 8.2 },
  words: [
    {
      text: "she",
      start: 0.4,
      end: 1.0,
      accuracy: 9.9,
      phones: [
        { phone: "SH", start: 0.4, end: 0.7, score: 1.99, mispronunciation_probability: 0.01, flagged: false },
        { phone: "IY", start: 0.7, end: 1.0, score: 1.93, mispronunciation_probability: 0.02, flagged: false },
      ],
    },
    {
      text: "world",
      start: 2.2,
      end: 2.8,
      accuracy: 4.1,
      phones: [
        { phone: "W", start: 2.2, end: 2.4, score: 1.1, mispronunciation_probability: 0.8, flagged: true },
        { phone: "ER", start: 2.4, end: 2.8, score: 1.6, mispronunciation_probability: 0.1, flagged: false },
      ],
    },
  ],
  warnings: [],
  timings: { decode_s: 0.1, align_s: 4.2, score_s: 0.1 },
};

export const SAMPLE_PROMPTS = [
  { id: "p01", text: "She is out of this world." },
  { id: "p02", text: "Please call Stella." },
];

/** The same recording as SAMPLE_ASSESSMENT, scored by the traditional-feature baseline (compare=baseline). */
export const SAMPLE_BASELINE = {
  label: "traditional features (MFCC + prosody)",
  sentence: { accuracy: 6.1, fluency: 6.4, prosodic: 6.2, total: 6.0 },
  words: [
    { ...SAMPLE_ASSESSMENT.words[0], accuracy: 7.4, phones: SAMPLE_ASSESSMENT.words[0].phones.map((p) => ({ ...p, flagged: false })) },
    { ...SAMPLE_ASSESSMENT.words[1], accuracy: 6.2, phones: SAMPLE_ASSESSMENT.words[1].phones.map((p) => ({ ...p, flagged: false })) },
  ],
};

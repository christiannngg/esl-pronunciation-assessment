/** Plain-language names for the sounds (ARPAbet symbols from the aligner), so a learner reads "th as in think", not "TH". */
interface Sound {
  /** How to write the sound for a learner */
  spell: string;
  /** A common word that has it */
  example: string;
}

const SOUNDS: Record<string, Sound> = {
  AA: { spell: "ah", example: "father" },
  AE: { spell: "a", example: "cat" },
  AH: { spell: "uh", example: "cup" },
  AO: { spell: "aw", example: "thought" },
  AW: { spell: "ow", example: "now" },
  AY: { spell: "eye", example: "my" },
  B: { spell: "b", example: "bat" },
  CH: { spell: "ch", example: "chair" },
  D: { spell: "d", example: "dog" },
  DH: { spell: "th (soft)", example: "this" },
  EH: { spell: "e", example: "bed" },
  ER: { spell: "er", example: "bird" },
  EY: { spell: "ay", example: "say" },
  F: { spell: "f", example: "fan" },
  G: { spell: "g", example: "go" },
  HH: { spell: "h", example: "hat" },
  IH: { spell: "i", example: "sit" },
  IY: { spell: "ee", example: "see" },
  JH: { spell: "j", example: "jump" },
  K: { spell: "k", example: "key" },
  L: { spell: "l", example: "love" },
  M: { spell: "m", example: "man" },
  N: { spell: "n", example: "no" },
  NG: { spell: "ng", example: "sing" },
  OW: { spell: "oh", example: "go" },
  OY: { spell: "oy", example: "boy" },
  P: { spell: "p", example: "pen" },
  R: { spell: "r", example: "red" },
  S: { spell: "s", example: "sun" },
  SH: { spell: "sh", example: "ship" },
  T: { spell: "t", example: "top" },
  TH: { spell: "th (hard)", example: "think" },
  UH: { spell: "oo (short)", example: "book" },
  UW: { spell: "oo", example: "food" },
  V: { spell: "v", example: "van" },
  W: { spell: "w", example: "we" },
  Y: { spell: "y", example: "yes" },
  Z: { spell: "z", example: "zoo" },
  ZH: { spell: "zh", example: "vision" },
};

/** "AH0", "ah" and "AH" are the same sound: stress digits and case do not matter. */
export function soundKey(symbol: string): string {
  return symbol.replace(/[0-9]/g, "").toUpperCase();
}

/** `{ spell: "th (hard)", text: "th (hard) as in think" }`; an unknown symbol is shown as it is. */
export function describeSound(symbol: string): { spell: string; text: string } {
  const sound = SOUNDS[soundKey(symbol)];
  if (!sound) return { spell: symbol, text: symbol };
  return { spell: sound.spell, text: `${sound.spell} as in “${sound.example}”` };
}

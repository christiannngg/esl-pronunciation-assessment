import type { Prompt } from "../api/types";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { NativeSelect } from "@/components/ui/native-select";

interface Props {
  prompts: Prompt[];
  selectedId: string;
  disabled: boolean;
  onSelect: (id: string) => void;
  /** Learner view: just the sentence and a Next button, no list. */
  simple?: boolean;
}

export function PromptPicker({ prompts, selectedId, disabled, onSelect, simple = false }: Props) {
  const selected = prompts.find((prompt) => prompt.id === selectedId);
  const index = Math.max(0, prompts.findIndex((prompt) => prompt.id === selectedId));
  const nextPrompt = () => {
    onSelect(prompts[(index + 1) % prompts.length].id);
  };

  return (
    <section aria-labelledby="sentence-heading" className="border-y border-border py-10">
      <h2 id="sentence-heading" className="visually-hidden sr-only">
        Sentence to read
      </h2>
      <p className="mb-4 text-[0.7rem] font-semibold uppercase tracking-[0.3em] text-muted-foreground" aria-hidden="true">
        Sentence {String(index + 1).padStart(2, "0")} / {String(prompts.length).padStart(2, "0")}
      </p>
      <p className="mb-10 max-w-[22ch] text-4xl font-bold leading-[1.1] sm:text-5xl" lang="en">
        {selected?.text}
      </p>
      <div className="flex flex-wrap items-end gap-3">
        {!simple && (
        <div className="flex min-w-[260px] flex-1 flex-col gap-2">
          <Label htmlFor="sentence-select">Choose a sentence</Label>
          <NativeSelect id="sentence-select" value={selectedId} disabled={disabled} onChange={(event) => onSelect(event.target.value)}>
            {prompts.map((prompt, i) => (
              <option key={prompt.id} value={prompt.id}>
                {i + 1}. {prompt.text}
              </option>
            ))}
          </NativeSelect>
        </div>
        )}
        <Button type="button" variant="outline" disabled={disabled} onClick={nextPrompt}>
          Next sentence
        </Button>
      </div>
    </section>
  );
}

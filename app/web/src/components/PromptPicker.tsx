import type { Prompt } from "../api/types";

interface Props {
  prompts: Prompt[];
  selectedId: string;
  disabled: boolean;
  onSelect: (id: string) => void;
}

export function PromptPicker({ prompts, selectedId, disabled, onSelect }: Props) {
  const selected = prompts.find((prompt) => prompt.id === selectedId);
  const nextPrompt = () => {
    const index = prompts.findIndex((prompt) => prompt.id === selectedId);
    onSelect(prompts[(index + 1) % prompts.length].id);
  };

  return (
    <section aria-labelledby="sentence-heading">
      <h2 id="sentence-heading" className="visually-hidden">
        Sentence to read
      </h2>
      <p className="sentence" lang="en">
        {selected?.text}
      </p>
      <div className="row">
        <label className="field">
          Choose a sentence
          <select value={selectedId} disabled={disabled} onChange={(event) => onSelect(event.target.value)}>
            {prompts.map((prompt, index) => (
              <option key={prompt.id} value={prompt.id}>
                {index + 1}. {prompt.text}
              </option>
            ))}
          </select>
        </label>
        <button type="button" className="secondary" disabled={disabled} onClick={nextPrompt}>
          Next sentence
        </button>
      </div>
    </section>
  );
}

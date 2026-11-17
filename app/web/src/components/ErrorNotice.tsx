import type { ApiError } from "../api/client";
import { describeError } from "../copy/errors";

export function ErrorNotice({ error }: { error: ApiError }) {
  const { title, advice } = describeError(error);
  return (
    <div role="alert" className="notice error">
      <strong>{title}</strong>
      <p>{advice}</p>
    </div>
  );
}

import type { ApiError } from "../api/client";
import { describeError } from "../copy/errors";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { TriangleAlert } from "lucide-react";

export function ErrorNotice({ error }: { error: ApiError }) {
  const { title, advice } = describeError(error);
  return (
    <Alert variant="destructive" className="my-6">
      <AlertTitle className="flex items-center gap-2 text-base normal-case tracking-normal text-destructive">
        <TriangleAlert aria-hidden="true" className="size-4" />
        <strong>{title}</strong>
      </AlertTitle>
      <AlertDescription>
        <p>{advice}</p>
      </AlertDescription>
    </Alert>
  );
}

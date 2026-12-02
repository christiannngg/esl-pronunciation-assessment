import * as React from "react";
import { cn } from "@/lib/utils";

/** A native checkbox (so browsers, screen readers and Playwright treat it as one), drawn the shadcn way. */
function Checkbox({ className, ...props }: Omit<React.ComponentProps<"input">, "type">) {
  return (
    <input
      type="checkbox"
      data-slot="checkbox"
      className={cn(
        "peer size-4 shrink-0 cursor-pointer appearance-none rounded-sm border border-foreground/60 bg-transparent outline-none transition-colors checked:border-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background disabled:cursor-not-allowed disabled:opacity-40",
        className,
      )}
      {...props}
    />
  );
}

export { Checkbox };

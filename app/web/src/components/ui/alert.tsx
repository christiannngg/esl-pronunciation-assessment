import { cva, type VariantProps } from "class-variance-authority";
import * as React from "react";
import { cn } from "@/lib/utils";

const alertVariants = cva("relative w-full rounded-md border border-l-4 px-4 py-3 text-sm", {
  variants: {
    variant: {
      default: "border-border border-l-foreground bg-card text-card-foreground",
      warning: "border-mostly/40 border-l-mostly bg-mostly/10 text-foreground",
      destructive: "border-destructive/50 border-l-destructive bg-destructive/10 text-foreground",
    },
  },
  defaultVariants: { variant: "default" },
});

function Alert({ className, variant, role = "alert", ...props }: React.ComponentProps<"div"> & VariantProps<typeof alertVariants>) {
  return <div data-slot="alert" role={role} className={cn(alertVariants({ variant }), className)} {...props} />;
}
function AlertTitle({ className, ...props }: React.ComponentProps<"div">) {
  return <div data-slot="alert-title" className={cn("font-semibold uppercase tracking-[0.14em]", className)} {...props} />;
}
function AlertDescription({ className, ...props }: React.ComponentProps<"div">) {
  return <div data-slot="alert-description" className={cn("mt-1 text-muted-foreground", className)} {...props} />;
}

export { Alert, AlertDescription, AlertTitle };

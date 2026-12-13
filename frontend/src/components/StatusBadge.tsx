interface StatusBadgeProps {
  variant: "pass" | "warn" | "fail" | "neutral" | "accent";
  label: string;
}

export function StatusBadge({ variant, label }: StatusBadgeProps) {
  return <span className={`badge badge-${variant}`}>{label}</span>;
}

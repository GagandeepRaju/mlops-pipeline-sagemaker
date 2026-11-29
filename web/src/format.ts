export function when(iso: string | null): string {
  if (!iso) return "";
  return new Date(iso).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

export function duration(seconds: number | null): string {
  if (seconds == null) return "";
  if (seconds < 60) return `${seconds} s`;
  const minutes = Math.floor(seconds / 60);
  const rest = seconds % 60;
  return rest ? `${minutes} min ${rest} s` : `${minutes} min`;
}

export function percent(value: number | null | undefined, digits = 0): string {
  return value == null ? "n/a" : `${(value * 100).toFixed(digits)}%`;
}

export function auc(value: number | null | undefined): string {
  return value == null ? "n/a" : value.toFixed(3);
}

const FEATURES: Record<string, string> = {
  age: "Age",
  job: "Job",
  marital: "Marital status",
  education: "Education",
  default: "Credit in default",
  housing: "Housing loan",
  loan: "Personal loan",
  contact: "Contact method",
  month: "Month of the call",
  day_of_week: "Day of the week",
  campaign: "Calls in this campaign",
  pdays: "Days since last contact",
  previous: "Earlier contacts",
  poutcome: "Earlier campaign result",
  "emp.var.rate": "Employment variation rate",
  "cons.price.idx": "Consumer price index",
  "cons.conf.idx": "Consumer confidence",
  euribor3m: "Euribor 3-month rate",
  "nr.employed": "Number employed",
};

export function featureName(key: string): string {
  return FEATURES[key] ?? key;
}

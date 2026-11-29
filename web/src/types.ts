export interface Step {
  name: string;
  status: "Succeeded" | "Failed" | "Executing" | "Starting" | "Stopping" | "Stopped" | "Skipped" | "Waiting";
  seconds: number | null;
}

export interface Scores {
  auc: number;
  average_precision: number;
  yes_reached_calling_top_20_percent: number;
  threshold: number;
  precision: number;
  recall: number;
}

export interface Run {
  id: string;
  status: string;
  started: string | null;
  seconds: number | null;
  steps: Step[];
  outcome: "running" | "registered" | "gate_refused" | "failed" | "stopped";
  data: {
    rows: number;
    from: string;
    through: string;
    yes_rate: number;
    drift: Record<string, number> | null;
    newest: { from: string; rows: number; yes_rate: number } | null;
  } | null;
  evaluation: {
    challenger: Scores;
    champion: Scores | null;
    gate: { auc: number; auc_margin_over_champion: number };
    test_rows: number;
  } | null;
}

export interface Version {
  version: number;
  status: "Approved" | "PendingManualApproval" | "Rejected";
  created: string | null;
  commit: string | null;
  run: string | null;
  auc: number | null;
  reach: number | null;
}

export interface Status {
  connected: boolean;
  available: boolean;
  runs: Run[];
  versions: Version[];
  endpoint: { status: string; version: number | null; updated: string | null } | null;
}

export interface Prediction {
  probability: number;
  will_subscribe: boolean;
  threshold: number;
}

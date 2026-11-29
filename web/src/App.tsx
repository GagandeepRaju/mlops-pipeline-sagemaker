import { useEffect, useState } from "react";
import { auc, duration, featureName, percent, when } from "./format";
import TryModel from "./TryModel";
import type { Run, Status, Step, Version } from "./types";

const REPO = "https://github.com/GagandeepRaju/mlops-pipeline-sagemaker";

const STEP_NAMES: Record<string, string> = {
  PrepareData: "Check and split the data",
  TrainModel: "Train",
  EvaluateModel: "Test against production",
  QualityGate: "Quality gate",
  RegisterModel: "Register the version",
};

const OUTCOMES: Record<Run["outcome"], string> = {
  running: "Running now",
  registered: "Registered a new model version",
  gate_refused: "Stopped by the quality gate",
  failed: "Failed",
  stopped: "Stopped by hand",
};

const STEP_STATES: Record<Step["status"], string> = {
  Succeeded: "done",
  Failed: "failed",
  Executing: "running",
  Starting: "running",
  Stopping: "running",
  Stopped: "stopped",
  Skipped: "not run",
  Waiting: "waiting",
};

function Track({ steps }: { steps: Step[] }) {
  return (
    <ol className="track">
      {steps.map((step) => (
        <li key={step.name} className={`is-${step.status.toLowerCase()}`}>
          <span className="node" aria-hidden="true" />
          <span className="step-name">{STEP_NAMES[step.name] ?? step.name}</span>
          <span className="step-state">
            {step.name === "QualityGate" && step.status === "Failed" ? "refused" : STEP_STATES[step.status]}
            {step.seconds != null && step.status === "Succeeded" ? `, ${duration(step.seconds)}` : ""}
          </span>
        </li>
      ))}
    </ol>
  );
}

function RunCard({ run }: { run: Run }) {
  const { data, evaluation } = run;
  return (
    <li className={`run is-${run.outcome}`}>
      <div className="run-head">
        <h3>{OUTCOMES[run.outcome]}</h3>
        <p>
          {when(run.started)}
          {run.seconds != null ? `, took ${duration(run.seconds)}` : ""}
        </p>
      </div>
      <Track steps={run.steps} />
      {(data || evaluation) && (
        <p className="run-facts">
          {data && (
            <>
              Used {data.rows.toLocaleString()} calls, {data.from} to {data.through}.{" "}
            </>
          )}
          {evaluation && (
            <>
              New model scored <strong>{auc(evaluation.challenger.auc)}</strong> AUC on{" "}
              {evaluation.test_rows.toLocaleString()} held-out calls
              {evaluation.champion
                ? `; the production model scored ${auc(evaluation.champion.auc)} on the same calls.`
                : "; there was no production model to compare with."}
            </>
          )}
        </p>
      )}
    </li>
  );
}

function versionState(version: Version, inProduction: number | null): string {
  if (version.version === inProduction) return "In production";
  if (version.status === "Approved") return "Approved earlier";
  return version.status === "Rejected" ? "Rejected" : "Waiting for approval";
}

function Drift({ run }: { run: Run }) {
  const drift = run.data?.drift;
  if (!drift || !run.data?.newest) return null;
  const rows = Object.entries(drift).slice(0, 8);
  return (
    <section>
      <h2>Has the data changed?</h2>
      <p className="lead">
        Each run compares the newest calls (here {run.data.newest.rows.toLocaleString()} calls from{" "}
        {run.data.newest.from} on) with everything earlier, feature by feature. The score is the population
        stability index: under 0.1 is stable, over 0.25 is a large shift.
      </p>
      <ul className="drift">
        {rows.map(([feature, value]) => (
          <li key={feature}>
            <span className="drift-name">{featureName(feature)}</span>
            <span className="drift-bar" aria-hidden="true">
              <span className={value > 0.25 ? "is-large" : ""} style={{ width: `${Math.min(100, value * 100)}%` }} />
            </span>
            <span className="drift-value">{value.toFixed(2)}</span>
          </li>
        ))}
      </ul>
      <p className="note">
        In the newest calls {percent(run.data.newest.yes_rate)} of customers said yes, against{" "}
        {percent(run.data.yes_rate)} overall. The economy-wide figures moved the most: this data spans the 2008
        to 2010 financial crisis.
      </p>
    </section>
  );
}

export default function App() {
  const [status, setStatus] = useState<Status | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let timer = 0;
    let stopped = false;
    const load = async () => {
      let next = 60_000;
      try {
        const response = await fetch("api/status");
        if (!response.ok) throw new Error();
        const fresh = (await response.json()) as Status;
        if (stopped) return;
        setStatus(fresh);
        setFailed(false);
        // Check more often while a run is in progress.
        if (fresh.runs.some((run) => run.outcome === "running")) next = 20_000;
      } catch {
        if (!stopped) setFailed(true);
      }
      if (!stopped) timer = window.setTimeout(load, next);
    };
    void load();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, []);

  const production = status?.endpoint?.version ?? null;
  const live = status?.versions.find((version) => version.version === production);
  const latestWithData = status?.runs.find((run) => run.data?.drift);

  return (
    <div className="page">
      <header className="masthead">
        <nav className="masthead-links" aria-label="Project links">
          <a href="../">Gagandeep Raju's portfolio</a>
          <a href={REPO}>Source on GitHub</a>
        </nav>
        <h1>Built, tested and released by a pipeline.</h1>
        <p className="intro">
          A pipeline on Amazon SageMaker checks the data, retrains the model, tests it against the version in
          production, and registers it only if it holds up. This page reads the pipeline's real state from AWS.
          The model predicts which bank customers will accept a savings offer.
        </p>
      </header>

      <main>
        {failed && !status && <p className="notice">The status couldn't be loaded. Reload the page to try again.</p>}
        {status && !status.connected && (
          <p className="notice">This page isn't connected to AWS yet, so there is nothing to show.</p>
        )}
        {status?.connected && !status.available && (
          <p className="notice">AWS didn't answer just now. The page will try again in a minute.</p>
        )}

        {status?.available && (
          <>
            <section className="production">
              <h2>In production</h2>
              {status.endpoint && production ? (
                <p className="production-line">
                  <strong>Version {production}</strong> is answering requests
                  {status.endpoint.updated ? `, deployed ${when(status.endpoint.updated)}` : ""}.
                  {live?.auc != null && (
                    <>
                      {" "}
                      On customers it had never seen it scored {auc(live.auc)} AUC, and calling the fifth of
                      customers it ranks highest reaches {percent(live.reach)} of those who say yes.
                    </>
                  )}
                </p>
              ) : (
                <p className="production-line">No model has been deployed yet.</p>
              )}
            </section>

            <section>
              <h2>Pipeline runs</h2>
              {status.runs.length ? (
                <ul className="runs">
                  {status.runs.map((run) => (
                    <RunCard key={run.id} run={run} />
                  ))}
                </ul>
              ) : (
                <p className="lead">The pipeline hasn't run yet.</p>
              )}
            </section>

            <section>
              <h2>Model versions</h2>
              {status.versions.length ? (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th scope="col">Version</th>
                        <th scope="col">State</th>
                        <th scope="col" className="number">Test AUC</th>
                        <th scope="col" className="number">Reach in top 20%</th>
                        <th scope="col">Registered</th>
                        <th scope="col">Code</th>
                      </tr>
                    </thead>
                    <tbody>
                      {status.versions.map((version) => (
                        <tr key={version.version} className={version.version === production ? "is-live" : ""}>
                          <th scope="row">{version.version}</th>
                          <td>{versionState(version, production)}</td>
                          <td className="number">{auc(version.auc)}</td>
                          <td className="number">{percent(version.reach)}</td>
                          <td>{when(version.created)}</td>
                          <td>
                            {version.commit && version.commit !== "local" ? (
                              <a href={`${REPO}/commit/${version.commit}`}>{version.commit.slice(0, 7)}</a>
                            ) : (
                              "n/a"
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="lead">No version has passed the quality gate yet.</p>
              )}
            </section>

            {latestWithData && <Drift run={latestWithData} />}
            {status.endpoint && production && <TryModel />}
          </>
        )}

        <section className="how">
          <h2>How it is put together</h2>
          <p>
            GitHub Actions starts each run and signs in to AWS with short-lived credentials; no AWS keys are stored
            in GitHub. Every step runs as a SageMaker job in the same container the endpoint uses. A new model must
            reach an AUC of 0.75 on held-out customers and must not score worse than the production model on the
            same customers. Versions that pass wait in the model registry for a person to approve them; the
            deployment then tests the endpoint and rolls back if the test fails.
          </p>
          <p>
            Data: <a href="https://archive.ics.uci.edu/dataset/222/bank+marketing">Bank Marketing</a> by Moro,
            Cortez and Rita, UCI Machine Learning Repository, CC BY 4.0.
          </p>
        </section>
      </main>
    </div>
  );
}

import { useState, type FormEvent } from "react";
import { percent } from "./format";
import type { Prediction } from "./types";

// Three moments from the data. The economy-wide figures are the ones recorded for that month.
const CLIMATES = [
  { id: "2008", label: "May 2008, before the crisis", month: "may",
    values: { "emp.var.rate": 1.1, "cons.price.idx": 93.994, "cons.conf.idx": -36.4, euribor3m: 4.857, "nr.employed": 5191.0 } },
  { id: "2009", label: "April 2009, interest rates falling fast", month: "apr",
    values: { "emp.var.rate": -1.8, "cons.price.idx": 93.075, "cons.conf.idx": -47.1, euribor3m: 1.405, "nr.employed": 5099.1 } },
  { id: "2010", label: "October 2010, interest rates near zero", month: "oct",
    values: { "emp.var.rate": -1.1, "cons.price.idx": 94.601, "cons.conf.idx": -49.5, euribor3m: 0.977, "nr.employed": 4963.6 } },
];

const JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed", "services", "student", "technician", "unemployed"];
const EDUCATION: [string, string][] = [
  ["basic.4y", "Basic, 4 years"], ["basic.6y", "Basic, 6 years"], ["basic.9y", "Basic, 9 years"],
  ["high.school", "High school"], ["professional.course", "Professional course"], ["university.degree", "University degree"],
];
const EARLIER: [string, string][] = [
  ["nonexistent", "Never contacted before"], ["failure", "Said no last time"], ["success", "Said yes last time"],
];

export default function TryModel() {
  const [climate, setClimate] = useState("2008");
  const [age, setAge] = useState(41);
  const [job, setJob] = useState("technician");
  const [education, setEducation] = useState("high.school");
  const [contact, setContact] = useState("cellular");
  const [earlier, setEarlier] = useState("nonexistent");
  const [calls, setCalls] = useState(2);
  const [busy, setBusy] = useState(false);
  const [slow, setSlow] = useState(false);
  const [answer, setAnswer] = useState<Prediction | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  async function ask(event: FormEvent) {
    event.preventDefault();
    const chosen = CLIMATES.find((option) => option.id === climate) ?? CLIMATES[0];
    const contactedBefore = earlier !== "nonexistent";
    const customer = {
      age, job, education, contact,
      marital: "married", default: "no", housing: "yes", loan: "no",
      month: chosen.month, day_of_week: "tue",
      campaign: calls,
      // 999 is the dataset's way of saying "never contacted before".
      pdays: contactedBefore ? 6 : 999,
      previous: contactedBefore ? 1 : 0,
      poutcome: earlier,
      ...chosen.values,
    };
    setBusy(true);
    setSlow(false);
    setProblem(null);
    const timer = window.setTimeout(() => setSlow(true), 3000);
    try {
      const response = await fetch("api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(customer),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.error ?? `The server returned an error (${response.status}).`);
      setAnswer(body as Prediction);
    } catch (error) {
      setAnswer(null);
      setProblem(error instanceof Error ? error.message : "Something went wrong.");
    } finally {
      window.clearTimeout(timer);
      setBusy(false);
    }
  }

  return (
    <section>
      <h2>Ask the production model</h2>
      <p className="lead">
        Describe a customer and when the call is made. The answer comes from the SageMaker endpoint running the
        version shown above. The demo answers up to 20 questions a day.
      </p>
      <form className="ask" onSubmit={ask}>
        <label className="wide">
          When is the call?
          <select value={climate} onChange={(event) => setClimate(event.target.value)}>
            {CLIMATES.map((option) => (
              <option key={option.id} value={option.id}>{option.label}</option>
            ))}
          </select>
        </label>
        <label>
          Age
          <input type="number" min={17} max={100} required value={age} onChange={(event) => setAge(Number(event.target.value))} />
        </label>
        <label>
          Job
          <select className="is-capitalized" value={job} onChange={(event) => setJob(event.target.value)}>
            {JOBS.map((option) => (
              <option key={option} value={option}>{option.replace(".", "").replace("-", " ")}</option>
            ))}
          </select>
        </label>
        <label>
          Education
          <select value={education} onChange={(event) => setEducation(event.target.value)}>
            {EDUCATION.map(([value, label]) => (
              <option key={value} value={value}>{label}</option>
            ))}
          </select>
        </label>
        <label>
          Reached on
          <select value={contact} onChange={(event) => setContact(event.target.value)}>
            <option value="cellular">Mobile phone</option>
            <option value="telephone">Landline</option>
          </select>
        </label>
        <label>
          Earlier campaign
          <select value={earlier} onChange={(event) => setEarlier(event.target.value)}>
            {EARLIER.map(([value, label]) => (
              <option key={value} value={value}>{label}</option>
            ))}
          </select>
        </label>
        <label>
          Calls so far in this campaign
          <input type="number" min={1} max={50} required value={calls} onChange={(event) => setCalls(Number(event.target.value))} />
        </label>
        <button type="submit" className="button" disabled={busy}>
          {busy ? "Asking the model…" : "Ask the model"}
        </button>
      </form>

      <div className="answer" aria-live="polite">
        {busy && slow && <p>The endpoint is waking up. The first answer after a quiet spell can take a little while.</p>}
        {problem && <p className="is-problem">{problem}</p>}
        {answer && !busy && (
          <>
            <p className="answer-figure">{percent(answer.probability)}</p>
            <p>
              likely to say yes. {answer.will_subscribe
                ? "That is high enough for the model to put this customer on the call list."
                : "That is below the model's cut-off for the call list."}{" "}
              The cut-off is {percent(answer.threshold)}.
            </p>
          </>
        )}
      </div>
    </section>
  );
}

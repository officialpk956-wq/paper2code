"use client";
import { useState } from "react";
import Link from "next/link";
import { Icon } from "@/components/ui/Icon";
import { labs, type Lab } from "./labs";
import s from "./playground.module.css";

function Experiment({ lab }: { lab: Lab }) {
  const [a, setA] = useState(lab.controls[0].initial);
  const [b, setB] = useState(lab.controls[1].initial);
  const [policy, setPolicy] = useState(0);
  const results = lab.policies.map((_, i) => lab.evaluate(a, b, i));
  const current = results[policy];
  const format = (n: number) =>
    new Intl.NumberFormat("en", { maximumFractionDigits: 2 }).format(n);
  return (
    <div className={s.experiment}>
      <div className={s.intro}>
        <span>
          LAB {String(lab.id).padStart(2, "0")} / 30 · {lab.group}
        </span>
        <h1>{lab.title}</h1>
        <p>{lab.description}</p>
      </div>
      <div className={s.grid}>
        <section className={s.panel}>
          <h2>Experiment controls</h2>
          {lab.controls.map((c, i) => (
            <label className={s.control} key={c.label}>
              <span>
                {c.label}
                <output>{i === 0 ? a : b}</output>
              </span>
              <input
                type="range"
                min={c.min}
                max={c.max}
                value={i === 0 ? a : b}
                onChange={(e) =>
                  (i === 0 ? setA : setB)(Number(e.target.value))
                }
              />
              <small>
                {c.min} <span>{c.max}</span>
              </small>
            </label>
          ))}
          <fieldset className={s.policies}>
            <legend>Strategy</legend>
            {lab.policies.map((p, i) => (
              <button
                type="button"
                key={p}
                aria-pressed={policy === i}
                onClick={() => setPolicy(i)}
              >
                {p}
              </button>
            ))}
          </fieldset>
          <button
            className={s.reset}
            onClick={() => {
              setA(lab.controls[0].initial);
              setB(lab.controls[1].initial);
              setPolicy(0);
            }}
          >
            <Icon name="rotate" size={14} /> Reset experiment
          </button>
        </section>
        <section className={s.panel}>
          <div className={s.live}>
            <span /> Live calculation
          </div>
          <div className={s.metrics}>
            {lab.metrics.map((m, i) => (
              <div key={m}>
                <small>{m}</small>
                <strong>{format(current[i])}</strong>
              </div>
            ))}
          </div>
          {lab.metrics.map((metric, k) => {
            const max = Math.max(1, ...results.map((r) => r[k]));
            return (
              <div className={s.chart} key={metric}>
                <h3>{metric}</h3>
                {lab.policies.map((p, i) => (
                  <div
                    className={s.barRow}
                    key={p}
                    data-selected={i === policy}
                  >
                    <span>{p}</span>
                    <div className={s.track}>
                      <div
                        style={{
                          width: Math.max(0, (results[i][k] / max) * 100) + "%",
                        }}
                      />
                    </div>
                    <output>{format(results[i][k])}</output>
                  </div>
                ))}
              </div>
            );
          })}
        </section>
      </div>
      <aside className={s.note}>
        <h2>Explore the trade-off</h2>
        <p>
          Change one parameter at a time, compare each strategy, and explain why
          the two measurements change.{" "}
          {lab.id === 1 || lab.id === 2
            ? "This experiment uses a deterministic simulated request sequence."
            : "This experiment uses a simplified analytical model, not a production benchmark or full protocol implementation."}
        </p>
      </aside>
    </div>
  );
}
function Preview({ lab }: { lab: Lab }) {
  const values = lab.policies.map(
    (_, i) =>
      lab.evaluate(lab.controls[0].initial, lab.controls[1].initial, i)[0]
  );
  const max = Math.max(1, ...values);
  return (
    <div className={s.preview} aria-hidden="true">
      <div className={s.previewGrid} />
      {values.map((v, i) => (
        <div key={i} className={s.previewColumn}>
          <div style={{ height: Math.max(3, (v / max) * 100) + "%" }} />
          <span>{i + 1}</span>
        </div>
      ))}
    </div>
  );
}
export default function Playground() {
  const [selected, setSelected] = useState<number | null>(null);
  const [query, setQuery] = useState("");
  const [group, setGroup] = useState("All");
  const lab = selected === null ? null : labs[selected - 1];
  const filtered = labs
    .filter((l) => group === "All" || l.group === group)
    .filter((l) =>
      (l.title + " " + l.group + " " + String(l.id).padStart(2, "0"))
        .toLowerCase()
        .includes(query.toLowerCase())
    );
  return (
    <main className={s.workspace}>
      <header className={s.header}>
        <div className={s.brand}>
          <Icon name="lab" size={24} />
          <div>
            <span className={s.kicker}>SYSTEM DESIGN</span>
            <h2>Engineering playground</h2>
          </div>
        </div>
        <Link href="/system-design" className={s.build}>
          Build your own system <Icon name="arrow-right" />
        </Link>
      </header>
      {lab && selected !== null ? (
        <div className={s.body}>
          <aside className={s.sidebar}>
            <button className={s.back} onClick={() => setSelected(null)}>
              <Icon name="arrow-left" /> All experiments
            </button>
            <label className={s.search}>
              Find a lab
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search 30 experiments"
              />
            </label>
            <nav aria-label="Practice labs">
              {labs
                .filter((l) =>
                  (l.title + " " + l.group + " " + l.id)
                    .toLowerCase()
                    .includes(query.toLowerCase())
                )
                .map((l) => (
                  <button
                    key={l.id}
                    aria-current={selected === l.id ? "true" : undefined}
                    onClick={() => setSelected(l.id)}
                  >
                    <span>{String(l.id).padStart(2, "0")}</span>
                    <div>
                      {l.title}
                      <small>{l.group}</small>
                    </div>
                  </button>
                ))}
            </nav>
          </aside>
          <div className={s.content}>
            <Experiment key={selected} lab={lab} />
            <footer className={s.footer}>
              <button
                disabled={selected === 1}
                onClick={() => setSelected(selected - 1)}
              >
                Previous lab
              </button>
              <span>{selected} of 30</span>
              <button
                disabled={selected === 30}
                onClick={() => setSelected(selected + 1)}
              >
                Next lab
              </button>
            </footer>
          </div>
        </div>
      ) : (
        <div className={s.catalog}>
          <section className={s.hero}>
            <div>
              <span className={s.kicker}>30 HANDS-ON EXPERIMENTS</span>
              <h1>
                Learn systems by
                <br />
                changing them.
              </h1>
              <p>
                Explore the trade-offs behind distributed systems. Adjust real
                parameters, compare strategies, and see the numbers respond.
              </p>
              <button className={s.build} onClick={() => setSelected(1)}>
                Start experimenting <Icon name="arrow-right" />
              </button>
            </div>
            <div className={s.heroDiagram} aria-hidden="true">
              <div className={s.diagramNode}>
                <Icon name="network" size={30} />
                <span>Traffic</span>
              </div>
              <div className={s.diagramLine} />
              <div className={s.diagramNode}>
                <Icon name="layers" size={30} />
                <span>System</span>
              </div>
              <div className={s.diagramLine} />
              <div className={s.diagramNode}>
                <Icon name="lab" size={30} />
                <span>Measure</span>
              </div>
            </div>
          </section>
          <section className={s.catalogSection}>
            <div className={s.catalogTitle}>
              <div>
                <h2>Explore experiments</h2>
                <p>{filtered.length} of 30 labs</p>
              </div>
              <label className={s.catalogSearch}>
                <Icon name="search" />
                <input
                  aria-label="Search labs"
                  placeholder="Find an experiment"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
              </label>
            </div>
            <div className={s.filters} aria-label="Filter by topic">
              {["All", ...Array.from(new Set(labs.map((l) => l.group)))].map(
                (g) => (
                  <button
                    key={g}
                    aria-pressed={group === g}
                    onClick={() => setGroup(g)}
                  >
                    {g}
                  </button>
                )
              )}
            </div>
            <div className={s.cards}>
              {filtered.map((l) => (
                <button
                  className={s.card}
                  key={l.id}
                  onClick={() => setSelected(l.id)}
                >
                  <div className={s.cardTop}>
                    <span>LAB {String(l.id).padStart(2, "0")}</span>
                    <span>{l.group}</span>
                  </div>
                  <Preview lab={l} />
                  <div className={s.cardBody}>
                    <h3>{l.title}</h3>
                    <p>{l.description}</p>
                    <span className={s.open}>
                      Open experiment <Icon name="arrow-right" size={14} />
                    </span>
                  </div>
                </button>
              ))}
            </div>
            {!filtered.length && <p>No matching experiments.</p>}
          </section>
        </div>
      )}
    </main>
  );
}

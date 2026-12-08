import { useEffect, useState } from "react";
import {
  Alert, Badge, Box, Button, ColumnLayout, Container, ExpandableSection, FormField, Grid, Header,
  Input, Multiselect, Popover, SegmentedControl, Select, SpaceBetween, Spinner, StatusIndicator,
} from "@cloudscape-design/components";
import { api, LoadedDoc, Meta, SearchResponse } from "./api";
import Highlight from "./Highlight";

interface Props { meta: Meta; doc: LoadedDoc | null; onError: (m: string) => void }

const DEFAULT_METHODS = ["bm25", "lda", "embedding", "regex"];

export default function FindClause({ meta, doc, onError }: Props) {
  const [mode, setMode] = useState("category");
  const [cat, setCat] = useState(meta.categories[0].id);
  const [phrasing, setPhrasing] = useState("question");
  const [query, setQuery] = useState(meta.categories[0].question);
  const [methods, setMethods] = useState<string[]>(DEFAULT_METHODS);
  const [k, setK] = useState("5");
  const [res, setRes] = useState<SearchResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [passages, setPassages] = useState<string[] | null>(null);

  const category = meta.categories.find((c) => c.id === cat)!;
  useEffect(() => {
    if (mode !== "category") return;
    setQuery(phrasing === "title" ? category.case_title : phrasing === "keywords" ? category.keywords : category.question);
  }, [cat, phrasing, mode]);
  useEffect(() => { setRes(null); setPassages(null); }, [doc?.key]);

  async function run() {
    if (!doc) return;
    setBusy(true);
    try {
      const r = await api.search({
        key: doc.key, methods, k: Number(k), query,
        ...(mode === "category" ? { category: cat, phrasing } : {}),
      });
      setRes(r);
      if (r.annotated.length && !passages) setPassages((await api.passages(doc.key)).passages);
    } catch (e) {
      onError(`Search failed: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  }

  const label = (id: string) => meta.methods.find((m) => m.id === id)?.label ?? id;
  const ordered = meta.methods.filter((m) => methods.includes(m.id)).map((m) => m.id);
  const span = ordered.length <= 1 ? 12 : ordered.length === 2 ? 6 : ordered.length === 4 ? 6 : 4;

  return (
    <SpaceBetween size="l">
      <Container header={<Header variant="h2" description="Ask for a clause category or type your own question."
        actions={<Button variant="primary" iconName="search" loading={busy} disabled={!doc || !methods.length || !query.trim()} onClick={run}>Find passages</Button>}>
        Query</Header>}>
        <SpaceBetween size="l">
          <SegmentedControl selectedId={mode} onChange={({ detail }) => setMode(detail.selectedId)}
            options={[{ id: "category", text: "Clause category" }, { id: "free", text: "Free-text question" }]} />
          {mode === "category" && (
            <ColumnLayout columns={2}>
              <FormField label="Clause" description={`ToS;DR case ${category.case_id}: ${category.case_title}`}>
                <Select selectedOption={{ value: cat, label: category.label }}
                  onChange={({ detail }) => setCat(detail.selectedOption.value!)}
                  options={meta.categories.map((c) => ({ value: c.id, label: c.label, description: c.regex ? "Has ToS;DR regex" : "No ToS;DR regex" }))} />
              </FormField>
              <FormField label="Query phrasing" description="Wording strongly affects lexical methods.">
                <SegmentedControl selectedId={phrasing} onChange={({ detail }) => setPhrasing(detail.selectedId)}
                  options={meta.phrasings.map((p) => ({ id: p.id, text: p.label }))} />
              </FormField>
            </ColumnLayout>
          )}
          <FormField label={mode === "category" ? "Query (editable)" : "Question"} stretch>
            <Input value={query} onChange={({ detail }) => setQuery(detail.value)}
              onKeyDown={({ detail }) => { if (detail.key === "Enter") run(); }}
              placeholder="Can they sell my personal data?" />
          </FormField>
          <ColumnLayout columns={2}>
            <FormField label="Methods" description="Results appear side by side.">
              <Multiselect
                selectedOptions={meta.methods.filter((m) => methods.includes(m.id)).map((m) => ({ value: m.id, label: m.label }))}
                onChange={({ detail }) => setMethods(detail.selectedOptions.map((o) => o.value!))}
                options={meta.methods.map((m) => ({
                  value: m.id, label: m.label, description: m.description,
                  disabled: m.id === "regex" && mode === "free",
                }))}
                placeholder="Choose methods" />
            </FormField>
            <FormField label="Passages per method">
              <Select selectedOption={{ value: k, label: k }} onChange={({ detail }) => setK(detail.selectedOption.value!)}
                options={["3", "5", "10", "15"].map((v) => ({ value: v, label: v }))} />
            </FormField>
          </ColumnLayout>
          {methods.includes("llm") && (
            <Alert type="info">The LLM re-ranker ({meta.llm_model}) runs locally and judges the top 10 embedding
              candidates. The first query loads the model and can take 20 to 40 seconds.</Alert>
          )}
        </SpaceBetween>
      </Container>

      {!doc && <Alert type="info" header="No policy loaded">Load a policy above to search it.</Alert>}
      {busy && <Box textAlign="center"><Spinner size="large" /></Box>}

      {res && !busy && (
        <SpaceBetween size="l">
          {mode === "category" && doc?.source === "corpus" && (
            <Alert type={res.annotated.length ? "success" : "info"}>
              {res.annotated.length
                ? `ToS;DR reviewers annotated ${res.annotated.length} passage(s) in this policy for this clause. They carry an "Annotated" badge.`
                : "ToS;DR has no annotation for this clause in this policy."}
            </Alert>
          )}
          <Grid gridDefinition={ordered.map(() => ({ colspan: { default: 12, m: span } }))}>
            {ordered.map((m) => {
              const r = res.results.find((x) => x.method === m)!;
              return (
                <Container key={m} fitHeight
                  header={<Header variant="h3"
                    info={<Popover content={meta.methods.find((x) => x.id === m)?.description} header={label(m)} triggerType="custom"><Button variant="inline-icon" iconName="status-info" ariaLabel="About" /></Popover>}
                    description={r.annotated_ranks.length ? `Annotated passage rank: ${r.annotated_ranks.join(", ")}` : undefined}>
                    {label(m)}</Header>}>
                  {!r.available ? (
                    <StatusIndicator type="stopped">No ToS;DR regex for this query</StatusIndicator>
                  ) : r.hits.length === 0 ? (
                    <StatusIndicator type="info">No passage matches</StatusIndicator>
                  ) : (
                    <SpaceBetween size="s">
                      {r.hits.map((h, i) => {
                        const top = Math.max(...r.hits.map((x) => x.score), 1e-9);
                        const pct = Math.max(4, Math.min(100, (h.score / top) * 100));
                        return (
                          <div key={h.pidx} className={`cf-hit${h.annotated ? " cf-hit--annotated" : ""}`}>
                            <div className="cf-hit-head">
                              <span className="cf-rank">{i + 1}</span>
                              <span className="cf-meta">Passage {h.pidx}</span>
                              <span className="cf-spacer" />
                              {h.annotated && <Badge color="green">Annotated</Badge>}
                              <span className="cf-meta">
                                {m === "llm" && h.llm_judged ? `P(yes) ${h.score.toFixed(2)}` : h.score.toFixed(2)}
                              </span>
                              {m !== "regex" && <span className="cf-meter" aria-hidden><span style={{ width: `${pct}%` }} /></span>}
                            </div>
                            <div className="cf-text"><Highlight text={h.text} terms={res.terms} limit={700} /></div>
                          </div>
                        );
                      })}
                    </SpaceBetween>
                  )}
                </Container>
              );
            })}
          </Grid>
          {passages && res.annotated.length > 0 && (
            <ExpandableSection variant="container" headerText="ToS;DR-annotated passages">
              <SpaceBetween size="s">
                {res.annotated.map((p) => (
                  <Box key={p} variant="p"><Badge color="green">passage {p}</Badge> {passages[p]}</Box>
                ))}
              </SpaceBetween>
            </ExpandableSection>
          )}
        </SpaceBetween>
      )}
    </SpaceBetween>
  );
}

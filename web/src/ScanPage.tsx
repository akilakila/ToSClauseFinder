import { useEffect, useState } from "react";
import {
  Alert, Box, Button, Container, FormField, Header, Multiselect, SegmentedControl, SpaceBetween,
  StatusIndicator, Table,
} from "@cloudscape-design/components";
import { api, LoadedDoc, Meta, ScanResponse } from "./api";

interface Props { meta: Meta; doc: LoadedDoc | null; onError: (m: string) => void }

export default function ScanPage({ meta, doc, onError }: Props) {
  const [methods, setMethods] = useState<string[]>(["bm25", "lda", "embedding", "regex"]);
  const [phrasing, setPhrasing] = useState("question");
  const [res, setRes] = useState<ScanResponse | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => setRes(null), [doc?.key]);

  async function run() {
    if (!doc) return;
    setBusy(true);
    try {
      setRes(await api.scan({ key: doc.key, methods, phrasing }));
    } catch (e) {
      onError(`Scan failed: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  }

  const ordered = meta.methods.filter((m) => (res ? Object.keys(res.rows[0]?.methods ?? {}) : methods).includes(m.id));
  const columns = [
    { id: "clause", header: "Clause", cell: (r: ScanResponse["rows"][number]) => <Box fontWeight="bold">{r.label}</Box>, isRowHeader: true },
    ...ordered.map((m) => ({
      id: m.id, header: m.label,
      cell: (r: ScanResponse["rows"][number]) => {
        const c = r.methods[m.id];
        if (!c) return <StatusIndicator type="stopped">n/a</StatusIndicator>;
        const s = m.id === "regex" ? "" : ` ${c.score.toFixed(2)}`;
        if (c.found === null) return <Box>{c.score.toFixed(2)} (p{c.pidx})</Box>;
        return (
          <StatusIndicator type={c.found ? "success" : "stopped"}>
            {c.found ? "Found" : "Not found"}<Box variant="small" display="inline" color="text-body-secondary">{s} · p{c.pidx}</Box>
          </StatusIndicator>
        );
      },
    })),
    ...(doc?.source === "corpus" ? [{
      id: "annotated", header: "ToS;DR annotated",
      cell: (r: ScanResponse["rows"][number]) => r.annotated
        ? <StatusIndicator type="success">Yes</StatusIndicator>
        : <StatusIndicator type="stopped">No</StatusIndicator>,
    }] : []),
  ];

  return (
    <SpaceBetween size="l">
      <Container header={<Header variant="h2"
        description="Check the policy for every clause category at once."
        actions={<Button variant="primary" loading={busy} disabled={!doc || !methods.length} onClick={run}>Scan policy</Button>}>
        Scan settings</Header>}>
        <SpaceBetween size="l">
          <FormField label="Methods">
            <Multiselect
              selectedOptions={meta.methods.filter((m) => methods.includes(m.id)).map((m) => ({ value: m.id, label: m.label }))}
              onChange={({ detail }) => setMethods(detail.selectedOptions.map((o) => o.value!))}
              options={meta.methods.map((m) => ({ value: m.id, label: m.label, description: m.description }))} />
          </FormField>
          <FormField label="Query phrasing" description="Used by all methods except the regex.">
            <SegmentedControl selectedId={phrasing} onChange={({ detail }) => setPhrasing(detail.selectedId)}
              options={meta.phrasings.map((p) => ({ id: p.id, text: p.label }))} />
          </FormField>
        </SpaceBetween>
      </Container>
      {!doc && <Alert type="info" header="No policy loaded">Load a policy above to scan it.</Alert>}
      {(res || busy) && (
        <Table
          header={<Header variant="h2" counter={res ? `(${res.rows.length})` : undefined}
            description={res?.calibrated
              ? "Found = best passage clears the threshold that maximised F1 on the ToS;DR detection evaluation (LLM: P(yes) ≥ 0.5). p# is the best passage."
              : "Thresholds not calibrated; run the evaluation first."}>Clause checklist</Header>}
          loading={busy}
          loadingText="Scanning all clauses"
          items={res?.rows ?? []}
          columnDefinitions={columns}
          variant="container"
          wrapLines
        />
      )}
    </SpaceBetween>
  );
}

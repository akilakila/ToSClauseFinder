import { useEffect, useState } from "react";
import { Alert, Box, Container, Header, SpaceBetween, Spinner, Table, Tabs } from "@cloudscape-design/components";
import { api, Results, Row } from "./api";

function DataTable({ title, rows, description, highlight }: { title: string; rows: Row[]; description?: string; highlight?: string }) {
  if (!rows.length) return <Alert type="info" header={title}>No results yet. Run the evaluation scripts.</Alert>;
  const keys = Object.keys(rows[0]);
  const best = highlight ? Math.max(...rows.map((r) => Number(r[highlight]) || 0)) : null;
  return (
    <Table
      variant="container"
      header={<Header variant="h2" counter={`(${rows.length})`} description={description}>{title}</Header>}
      items={rows}
      columnDefinitions={keys.map((k) => ({
        id: k, header: k,
        cell: (r: Row) => {
          const v = r[k];
          const txt = typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(3)) : (v ?? "-");
          return k === highlight && Number(v) === best ? <Box fontWeight="bold" color="text-status-success">{txt}</Box> : txt;
        },
        sortingField: k,
      }))}
      sortingDisabled={false}
      wrapLines={false}
      stickyHeader
    />
  );
}

function pivot(rows: Row[]): Row[] {
  const cats = [...new Set(rows.map((r) => String(r.category)))];
  return cats.map((c) => {
    const out: Row = { category: c.replace(/_/g, " ") };
    rows.filter((r) => r.category === c).forEach((r) => {
      out[r.phrasing === "-" ? String(r.method) : `${r.method} / ${r.phrasing}`] = r.AP as number;
    });
    return out;
  });
}

export default function EvaluationPage() {
  const [res, setRes] = useState<Results | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.results().then(setRes).catch((e) => setErr(e.message)); }, []);
  if (err) return <Alert type="error">{err}</Alert>;
  if (!res) return <Box textAlign="center"><Spinner size="large" /></Box>;
  return (
    <Tabs tabs={[
      {
        id: "retrieval", label: "Passage retrieval",
        content: (
          <SpaceBetween size="l">
            <DataTable title="Within-document retrieval, macro over categories" rows={res.retrieval_macro} highlight="MAP"
              description="Rank one policy's passages; reviewer-annotated passages are relevant. Regex is averaged over the 6 categories that have a pattern." />
            <DataTable title="MAP by clause" rows={pivot(res.retrieval_by_category)} />
          </SpaceBetween>
        ),
      },
      {
        id: "detection", label: "Clause detection",
        content: <DataTable title="Document contains the clause vs. not" rows={res.detection} highlight="ROC_AUC"
          description="Document score = best passage score. Negatives: comprehensively reviewed services with no point for the case." />,
      },
      {
        id: "llm", label: "LLM re-ranker",
        content: (
          <SpaceBetween size="l">
            <DataTable title="Retrieval on the LLM sample" rows={res.llm_retrieval} highlight="MAP"
              description="Up to 40 annotated documents per clause; the LLM re-ranks the top 10 embedding candidates (user-question phrasing)." />
            <DataTable title="Detection on the LLM sample" rows={res.llm_detection} highlight="ROC_AUC"
              description="Positives plus 100 sampled negatives per clause; score = max P(yes) over the top 3 embedding candidates." />
          </SpaceBetween>
        ),
      },
      {
        id: "alignment", label: "Annotation alignment",
        content: <DataTable title="Reviewer quotes located in passages" rows={res.alignment} />,
      },
    ]} />
  );
}

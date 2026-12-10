import { useEffect, useState } from "react";
import {
  AppLayout, Box, BreadcrumbGroup, ContentLayout, Flashbar, FlashbarProps, Header, HelpPanel, Link,
  SideNavigation, Spinner, TopNavigation,
} from "@cloudscape-design/components";
import { applyMode, Mode } from "@cloudscape-design/global-styles";
import { api, CorpusDoc, LoadedDoc, Meta } from "./api";
import PolicyPanel from "./PolicyPanel";
import FindClause from "./FindClause";
import ScanPage from "./ScanPage";
import EvaluationPage from "./EvaluationPage";
import "./app.css";

const LOGO = "data:image/svg+xml;utf8," + encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="8" fill="#0972d3"/>' +
  '<path d="M10 8h9l5 5v11a2 2 0 0 1-2 2H10a2 2 0 0 1-2-2V10a2 2 0 0 1 2-2z" fill="#fff"/>' +
  '<path d="M12 15h8M12 19h5" stroke="#0972d3" stroke-width="2" stroke-linecap="round"/></svg>'
);

const PAGES: Record<string, { title: string; description: string }> = {
  "#/find": { title: "Find a clause", description: "Rank a policy's passages for one clause or question and compare retrieval methods side by side." },
  "#/scan": { title: "Scan all clauses", description: "Flag which of the eight target clauses a policy appears to contain." },
  "#/evaluation": { title: "Evaluation", description: "Retrieval and detection results against ToS;DR reviewer annotations." },
};

export default function App() {
  const [page, setPage] = useState(PAGES[window.location.hash] ? window.location.hash : "#/find");
  const [meta, setMeta] = useState<Meta | null>(null);
  const [corpus, setCorpus] = useState<CorpusDoc[]>([]);
  const [doc, setDoc] = useState<LoadedDoc | null>(null);
  const [flash, setFlash] = useState<FlashbarProps.MessageDefinition[]>([]);
  const [dark, setDark] = useState(false);
  const [toolsOpen, setToolsOpen] = useState(false);

  useEffect(() => {
    Promise.all([api.meta(), api.corpus()]).then(([m, c]) => { setMeta(m); setCorpus(c); })
      .catch((e) => error(`Could not reach the ClauseFinder API: ${e.message}`));
    const onHash = () => PAGES[window.location.hash] && setPage(window.location.hash);
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  useEffect(() => applyMode(dark ? Mode.Dark : Mode.Light), [dark]);

  function error(content: string) {
    const id = String(Date.now());
    setFlash((f) => [...f, { id, type: "error", content, dismissible: true, onDismiss: () => setFlash((x) => x.filter((i) => i.id !== id)) }]);
  }
  function loaded(d: LoadedDoc) {
    setDoc(d);
    const id = String(Date.now());
    setFlash([{ id, type: "success", content: `Loaded ${d.title} (${d.n_passages} passages).`, dismissible: true, onDismiss: () => setFlash((x) => x.filter((i) => i.id !== id)) }]);
  }

  const info = PAGES[page];
  return (
    <>
      <div id="cf-top">
        <TopNavigation
          identity={{ href: "#/find", title: "ClauseFinder", logo: { src: LOGO, alt: "ClauseFinder" } }}
          utilities={[
            { type: "button", text: dark ? "Light mode" : "Dark mode", onClick: () => setDark(!dark) },
            { type: "button", text: "ToS;DR", href: "https://tosdr.org", external: true, externalIconAriaLabel: "(opens in a new tab)" },
          ]}
        />
      </div>
      <AppLayout
        headerSelector="#cf-top"
        headerVariant="high-contrast"
        navigation={
          <SideNavigation
            header={{ href: "#/find", text: "ClauseFinder" }}
            activeHref={page}
            onFollow={(e) => { e.preventDefault(); window.location.hash = e.detail.href; setPage(e.detail.href); }}
            items={[
              { type: "link", text: "Find a clause", href: "#/find" },
              { type: "link", text: "Scan all clauses", href: "#/scan" },
              { type: "divider" },
              { type: "link", text: "Evaluation", href: "#/evaluation" },
              { type: "divider" },
              { type: "link", text: "ToS;DR dataset (Zenodo)", href: "https://zenodo.org/records/15012282", external: true },
            ]}
          />
        }
        breadcrumbs={<BreadcrumbGroup items={[{ text: "ClauseFinder", href: "#/find" }, { text: info.title, href: page }]} onFollow={(e) => { e.preventDefault(); window.location.hash = e.detail.href; }} />}
        notifications={<Flashbar items={flash} />}
        toolsOpen={toolsOpen}
        onToolsChange={({ detail }) => setToolsOpen(detail.open)}
        tools={
          <HelpPanel header={<h2>About ClauseFinder</h2>}>
            <p>ClauseFinder splits a policy into paragraph-level passages and ranks them for a clause.</p>
            <h3>Methods</h3>
            <ul>{meta?.methods.map((m) => <li key={m.id}><b>{m.label}</b>: {m.description}</li>)}</ul>
            <h3>Annotations</h3>
            <p>For ToS;DR corpus documents, passages quoted by ToS;DR reviewers are marked <b>Annotated</b>.
              Reviewers usually quote one passage per clause, so unmarked hits can still be relevant.</p>
            <p><Link external href="https://tosdr.org">ToS;DR</Link></p>
          </HelpPanel>
        }
        content={
          <ContentLayout headerVariant="high-contrast" maxContentWidth={1440} header={<Header variant="h1" description={info.description}>{info.title}</Header>}>
            {!meta ? <Box textAlign="center" padding="xxl"><Spinner size="large" /></Box> : (
              page === "#/evaluation" ? <EvaluationPage /> : (
                <div className="cf-stack">
                  <PolicyPanel corpus={corpus} doc={doc} onLoaded={loaded} onError={error} />
                  {page === "#/find" ? <FindClause meta={meta} doc={doc} onError={error} />
                    : <ScanPage meta={meta} doc={doc} onError={error} />}
                </div>
              )
            )}
          </ContentLayout>
        }
      />
    </>
  );
}

import { useMemo, useState } from "react";
import {
  Box, Button, Checkbox, Container, FileUpload, FormField, Header, Input, KeyValuePairs,
  Link, Select, SpaceBetween, StatusIndicator, Textarea, Tiles,
} from "@cloudscape-design/components";
import { api, CorpusDoc, LoadedDoc } from "./api";

interface Props {
  corpus: CorpusDoc[];
  doc: LoadedDoc | null;
  onLoaded: (d: LoadedDoc) => void;
  onError: (m: string) => void;
}

export default function PolicyPanel({ corpus, doc, onLoaded, onError }: Props) {
  const [source, setSource] = useState("corpus");
  const [annotatedOnly, setAnnotatedOnly] = useState(true);
  const [docId, setDocId] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [url, setUrl] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);

  const options = useMemo(
    () => corpus
      .filter((d) => !annotatedOnly || d.annotated.length > 0)
      .map((d) => ({
        value: String(d.doc_id), label: `${d.service} | ${d.name}`,
        description: d.annotated.length ? `${d.annotated.length} target clause(s) annotated` : "No target clauses annotated",
        tags: d.annotated.slice(0, 3).map((c) => c.replace(/_/g, " ")),
      })),
    [corpus, annotatedOnly]
  );
  const selected = options.find((o) => o.value === docId) ?? null;

  const canLoad = (source === "corpus" && !!docId) || (source === "text" && text.trim().length > 0)
    || (source === "url" && url.trim().length > 0) || (source === "upload" && files.length > 0);

  async function load() {
    setBusy(true);
    try {
      let d: LoadedDoc;
      if (source === "corpus") d = await api.loadCorpus(Number(docId));
      else if (source === "text") d = await api.loadText(text);
      else if (source === "url") d = await api.loadUrl(url.trim());
      else d = await api.upload(files[0]);
      onLoaded(d);
    } catch (e) {
      onError(`Could not load policy: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Container
      header={<Header variant="h2" description="Choose a policy to analyze. Corpus documents show ToS;DR reviewer annotations."
        actions={<Button variant="primary" loading={busy} disabled={!canLoad} onClick={load}>Load policy</Button>}>
        Policy</Header>}
    >
      <SpaceBetween size="l">
        <Tiles
          value={source}
          onChange={({ detail }) => setSource(detail.value)}
          columns={4}
          items={[
            { value: "corpus", label: "ToS;DR corpus", description: `${corpus.length} reviewed documents` },
            { value: "upload", label: "Upload file", description: "HTML or plain text" },
            { value: "text", label: "Paste text", description: "Copy from any site" },
            { value: "url", label: "URL", description: "Fetch a live policy" },
          ]}
        />
        {source === "corpus" && (
          <SpaceBetween size="s">
            <FormField label="Document" stretch>
              <Select
                selectedOption={selected}
                onChange={({ detail }) => setDocId(detail.selectedOption.value ?? null)}
                options={options}
                filteringType="auto"
                placeholder="Search by service or document name"
                virtualScroll
              />
            </FormField>
            <Checkbox checked={annotatedOnly} onChange={({ detail }) => setAnnotatedOnly(detail.checked)}>
              Only documents with target-clause annotations ({corpus.filter((d) => d.annotated.length).length})
            </Checkbox>
          </SpaceBetween>
        )}
        {source === "upload" && (
          <FormField label="Policy file" constraintText="HTML, HTM, TXT or MD">
            <FileUpload
              value={files}
              onChange={({ detail }) => setFiles(detail.value)}
              accept=".html,.htm,.txt,.md"
              i18nStrings={{
                uploadButtonText: () => "Choose file",
                dropzoneText: () => "Drop file to upload",
                removeFileAriaLabel: () => "Remove file",
                limitShowFewer: "Show fewer files",
                limitShowMore: "Show more files",
                errorIconAriaLabel: "Error",
              }}
              showFileSize
            />
          </FormField>
        )}
        {source === "text" && (
          <FormField label="Policy text" stretch>
            <Textarea value={text} onChange={({ detail }) => setText(detail.value)} rows={8}
              placeholder="Paste Terms of Service or Privacy Policy text" />
          </FormField>
        )}
        {source === "url" && (
          <FormField label="Policy URL" stretch>
            <Input value={url} onChange={({ detail }) => setUrl(detail.value)} type="url"
              placeholder="https://example.com/terms" />
          </FormField>
        )}
        {doc && (
          <KeyValuePairs
            columns={4}
            items={[
              { label: "Loaded policy", value: doc.url ? <Link href={doc.url} external>{doc.title}</Link> : doc.title },
              { label: "Passages", value: doc.n_passages },
              { label: "Source", value: <StatusIndicator type="success">{doc.source}</StatusIndicator> },
              {
                label: "ToS;DR annotations",
                value: doc.source !== "corpus" ? <Box color="text-status-inactive">Not available</Box>
                  : doc.annotated.length ? doc.annotated.map((c) => c.replace(/_/g, " ")).join(", ")
                    : "None for the target clauses",
              },
            ]}
          />
        )}
      </SpaceBetween>
    </Container>
  );
}

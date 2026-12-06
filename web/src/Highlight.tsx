export default function Highlight({ text, terms, limit }: { text: string; terms: string[]; limit?: number }) {
  const t = limit && text.length > limit ? text.slice(0, limit) + "..." : text;
  if (!terms.length) return <>{t}</>;
  const esc = terms.map((x) => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).sort((a, b) => b.length - a.length);
  const re = new RegExp(`\\b(${esc.join("|")})\\w*`, "gi");
  const parts: (string | JSX.Element)[] = [];
  let last = 0;
  for (const m of t.matchAll(re)) {
    parts.push(t.slice(last, m.index));
    parts.push(<mark key={m.index} className="cf-mark">{m[0]}</mark>);
    last = (m.index ?? 0) + m[0].length;
  }
  parts.push(t.slice(last));
  return <>{parts}</>;
}

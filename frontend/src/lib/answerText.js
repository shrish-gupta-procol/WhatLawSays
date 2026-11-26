// The companion's answers arrive as plain text with a little structure:
// paragraphs, "- " or "1. " lists, **bold**, *italic*, "quoted statute", and
// [n] citation markers. Models sometimes add other Markdown too: a "---" rule
// is dropped and a "## heading" becomes a bold line, so neither shows as raw
// symbols. This turns that text into data the page renders as React nodes.
// Nothing in it is ever treated as HTML.

const LIST_ITEM = /^\s*(?:[-*•]|(\d+)[.)])\s+(.*)$/;
const RULE = /^\s*([-*_])(?:\s*\1){2,}\s*$/;
const HEADING = /^\s*#{1,6}\s+(.*?)\s*#*\s*$/;
// [3] (or 【3】, as gpt-oss models sometimes write it), **bold**, *italic* or
// _italic_, or a quoted phrase. Every alternative is a single character class
// run to a closing mark, so the time taken grows with the length of the line
// and no faster. A text still streaming in often has a quote opened and not
// yet closed; a pattern with nested repeats spent minutes on such a line and
// froze the page.
const INLINE =
  /[[【](\d+)(?:†[^\]】]*)?[\]】]|\*\*([^*]+)\*\*|\*([^*\s][^*\n]*?)\*|(?<![\w])_([^_\s][^_\n]*?)_(?![\w])|["“]([^"”\n]+)["”]/g;
// A quote of one or two words ("seller") is ordinary text, not statute.
const STATUTE_WORDS = 3;

/** Inline pieces: { text } | { bold } | { em } | { quote } | { cite: n }. */
export function parseInline(line) {
  const pieces = [];
  const addText = (text) => {
    const previous = pieces[pieces.length - 1];
    if (previous && previous.text != null) previous.text += text;
    else pieces.push({ text });
  };
  let last = 0;
  for (const match of line.matchAll(INLINE)) {
    if (match.index > last) addText(line.slice(last, match.index));
    if (match[1]) pieces.push({ cite: Number(match[1]) });
    else if (match[2]) pieces.push({ bold: match[2] });
    else if (match[3] || match[4]) pieces.push({ em: match[3] || match[4] });
    else if (match[5].trim().split(/\s+/).length >= STATUTE_WORDS) pieces.push({ quote: match[5] });
    else addText(match[0]);
    last = match.index + match[0].length;
  }
  if (last < line.length) addText(line.slice(last));
  return pieces;
}

/** Blocks: { type: "p", inline } | { type: "ul" | "ol", items: [inline] }. */
export function parseAnswer(text) {
  const blocks = [];
  for (const chunk of (text || "").split(/\n\s*\n/)) {
    const lines = chunk.split("\n").filter((line) => line.trim());
    let paragraph = [];
    let list = null;
    const endParagraph = () => {
      if (paragraph.length) blocks.push({ type: "p", inline: parseInline(paragraph.join(" ")) });
      paragraph = [];
    };
    const endList = () => {
      if (list) blocks.push(list);
      list = null;
    };
    for (const line of lines) {
      if (RULE.test(line)) {
        endParagraph();
        endList();
        continue;
      }
      const heading = line.match(HEADING);
      if (heading) {
        endParagraph();
        endList();
        if (heading[1]) blocks.push({ type: "p", inline: [{ bold: heading[1].replace(/\*\*/g, "") }] });
        continue;
      }
      const item = line.match(LIST_ITEM);
      if (item) {
        endParagraph();
        const type = item[1] ? "ol" : "ul";
        if (!list || list.type !== type) {
          endList();
          list = { type, items: [] };
        }
        list.items.push(parseInline(item[2].trim()));
      } else if (list && /^\s{2,}/.test(line)) {
        // A wrapped continuation of the previous list item.
        list.items[list.items.length - 1].push({ text: ` ${line.trim()}` });
      } else {
        endList();
        paragraph.push(line.trim());
      }
    }
    endParagraph();
    endList();
  }
  return blocks;
}

/** Everything the person said in a conversation, for the full scenario analysis. */
export function situationFrom(messages) {
  return messages
    .filter((message) => message.role === "user")
    .map((message) => message.content.trim())
    .join("\n\n");
}

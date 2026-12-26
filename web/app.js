import { checkText, load } from "./check.js";

const $ = (id) => document.getElementById(id);
const EXAMPLE = `ARGUMENT

Separate facilities are lawful so long as they are equal. Plessy v. Ferguson, 163 U.S. 537 (1896). The school district relies on that rule. But see Brown v. Board of Education, 347 U.S. 483, 495, 74 S. Ct. 686 (1954).

The courts must defer to an agency's reasonable reading of an unclear statute. Chevron U.S.A. Inc. v. Natural Resources Defense Council, Inc., 467 U.S. 837, 842-43 (1984). It is for the courts, all the same, to say what the law is. Marbury v. Madison, 5 U.S. (1 Cranch) 137, 177 (1803).

A law that touches religion must pass the three-part test of Lemon v. Kurtzman, 403 U.S. 602 (1971). A suspect must be told of the right to remain silent. Miranda v. Arizona, 384 U.S. 436 (1968); see 384 U.S., at 444.

A district may not search a pupil's phone without cause. Harlow v. Westbrook Unified School District, 512 U.S. 911 (1994). See also Tinker v. Des Moines Independent Community School District, 393 U.S. 506 (1969).`;

let data;
const ready = Promise.all(["data/cases.txt", "data/orders.txt", "data/overruled.json"].map(async (path) => {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.text();
})).then(([cases, orders, overruled]) => {
  data = load(cases, orders, JSON.parse(overruled));
  $("check").disabled = false;
  $("check").textContent = "Check citations";
}).catch(() => {
  $("check").textContent = "Could not load";
  $("message").textContent = "The list of decisions could not be loaded. Please reload the page.";
});

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children.filter((x) => x !== null && x !== ""));
  return node;
}

const when = (day) => new Date(`${day}T00:00:00Z`).toLocaleDateString("en-US", { dateStyle: "long", timeZone: "UTC" });
const short = (x) => (x.cites[0].short ? x.text.trim() : x.text.replace(/\s+/g, " ").trim());
const link = (us) => `https://www.courtlistener.com/c/U.S./${us.replace(" U.S. ", "/")}/`;

/** What to say about a citation: how serious it is, a heading and the details. */
function explain(x) {
  const { status, cases, problems } = x.result;
  const [found] = cases;
  const details = [];
  // The page may be wrong, but the reader should still hear what became of the decision that is there.
  const fates = cases.flatMap((c) => c.records.map((r) =>
    `“${c.name}” was ${r.kind === "abandoned" ? "abandoned" : "overruled"}${r.part ? " in part" : ""} by ${r.by}, ${r.by_cite} (${r.year}).`));
  if (problems.includes("no name")) details.push("We could not read a case name in front of this citation, so we only looked up the page.");
  if (problems.includes("year")) details.push(`Your text says ${x.year}. This decision is from ${found.decided.slice(0, 4)}.`);
  if (problems.includes("name")) details.push(`Your text calls it “${x.name}”. We know the decision on that page as “${found.name}”.`);
  if (problems.includes("shared")) details.push("Several decisions start on this page, and your text gives no name. We show one of them.");
  if (problems.includes("parallel")) details.push("The parallel citations don't all lead to this decision.");
  if (status === "overruled") {
    const { records } = found;
    const whole = records.filter((r) => !r.part);
    const left = records.every((r) => r.kind === "abandoned");
    const heading = left ? (whole.length ? "Abandoned" : "Partly abandoned") : whole.length ? "Overruled" : "Overruled in part";
    return { level: whole.length ? "bad" : "partly", heading, details, records };
  }
  if (status === "found") {
    if (problems.length === 1 && problems[0] === "no name") return { level: "unknown", heading: "Found, but no name to compare", details };
    if (details.length) return { level: "check", heading: "Check the details", details };
    return { level: "fine", heading: "Found, no overruling in our list", details };
  }
  const messages = {
    "not found": ["check", "No decision found here", "No decision or order that we know of starts on this page. The citation may have a mistake, our list may have a gap, or the case may not exist."],
    "other name": ["check", "Another case is on this page", `We know this page for ${cases.slice(0, 3).map((c) => `“${c.name}”`).join(" and ")}.`],
    inside: ["check", "Not the first page", `“${found?.name}” starts at ${found?.us}. If you mean that decision, cite its first page.`],
    order: ["unknown", "An order, not a decision", "This page has only orders, such as refusals to hear a case. We don't check their names."],
    "maybe order": ["unknown", "Not checked: probably an order", "In volumes since 2014, pages after 800 are mostly orders, such as refusals to hear a case. We don't have a list of them."],
    "after the end": ["unknown", "Not checked: after July 2020", "This citation is from after our collection ends."],
    "no page": ["unknown", "Not checked: no page number", "The citation leaves the page blank."],
    "unknown reporter page": ["unknown", "Not checked", "We only know this decision's other citations. Try the one from the U.S. Reports."],
    short: ["unknown", "Short citation only", `Your text gives no full citation for this.${found ? ` The page is probably in ${cases.slice(0, 3).map((c) => `“${c.name}”`).join(" or ")}, ${found.us}.` : ""}`],
  };
  const [level, heading, text] = messages[status];
  return { level, heading, details: [text, ...fates] };
}

const ORDER = { bad: 0, partly: 1, check: 2, unknown: 3, fine: 4 };

const CERTAIN = new Set(["overruled", "found", "inside"]); // where we say which decision is meant

function card(entry) {
  const { x, said, places } = entry;
  const found = CERTAIN.has(x.result.status) ? x.result.cases[0] : null;
  const title = found?.name || x.name || short(x);
  const node = element("article", { className: `card ${said.level}`, id: `card-${entry.id}` },
    element("p", { className: "tag", textContent: said.heading }),
    element("h3", { textContent: title }),
    element("p", { className: "cite" },
      found?.us ? element("a", { href: link(found.us), rel: "noreferrer", target: "_blank", textContent: found.us }) : short(x),
      found ? `, decided ${found.decided.length > 4 ? when(found.decided) : `about ${found.decided}`}` : ""));
  for (const text of said.details) node.append(element("p", { textContent: text }));
  for (const r of said.records ?? []) {
    const verb = r.kind === "abandoned" ? "Abandoned" : "Overruled";
    node.append(element("p", {}, `${verb}${r.part ? " in part" : ""} by `, element("strong", { textContent: r.by }), `, ${r.by_cite} (${r.year}).`));
    if (r.quote) node.append(element("blockquote", {}, `“${r.quote.replace(/“|”/g, "’")}” `, element("a", { href: r.url, rel: "noreferrer", target: "_blank", textContent: "Read it" })));
    if (r.note) node.append(element("p", { className: "note", textContent: r.note }));
    if (r.source === "table") node.append(element("p", { className: "note" }, "Source: ", element("a", { href: "https://www.govinfo.gov/content/pkg/GPO-CONAN-2022/pdf/GPO-CONAN-2022-42.pdf", rel: "noreferrer", target: "_blank", textContent: "official table, 2022" }), r.printed ? `, which prints ${r.printed}` : ""));
  }
  const jump = element("button", { className: "jump", textContent: places.length > 1 ? `Cited ${places.length} times. Show the next` : "Show in text", ariaLabel: places.length > 1 ? `${title}: cited ${places.length} times. Show the next in the text` : `Show ${title} in the text` });
  let next = 0;
  jump.addEventListener("click", () => {
    const mark = $(`mark-${places[next++ % places.length]}`);
    mark.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center" });
    document.querySelector("mark.now")?.classList.remove("now");
    mark.classList.add("now");
  });
  node.append(jump);
  return node;
}

function show(text) {
  const results = checkText(text, data);
  const entries = new Map();
  const entryOf = results.map((x, i) => {
    if (x.of !== undefined) return null;
    // A citation without a name joins the same decision if the text names it elsewhere.
    const named = x.result.problems.includes("no name") && x.result.problems.length === 1 &&
      results.find((y) => y.name && y.result.status === x.result.status && y.result.cases[0].us === x.result.cases[0].us && !y.result.problems.length);
    const said = explain(named || x);
    // The same decision with the same finding gets one card, however often it is cited.
    const key = JSON.stringify([CERTAIN.has(x.result.status) ? x.result.cases[0].us || short(x) : short(x), said.heading, said.details]);
    if (!entries.has(key)) entries.set(key, { x, said, places: [], id: entries.size });
    entries.get(key).places.push(i);
    return entries.get(key);
  });
  results.forEach((x, i) => {
    if (x.of === undefined) return;
    entryOf[i] = entryOf[x.of];
    entryOf[i].places.push(i);
  });
  const sorted = [...entries.values()].sort((a, b) => ORDER[a.said.level] - ORDER[b.said.level] || a.id - b.id);
  const total = (...levels) => sorted.filter((x) => levels.includes(x.said.level)).length;
  const parts = [[total("bad", "partly"), "overruled or abandoned"], [total("check"), "to check"], [total("fine"), "with nothing found against them"], [total("unknown"), "not checked"]];
  $("summary").textContent = sorted.length
    ? `${sorted.length} ${sorted.length === 1 ? "citation" : "different citations"}: ${parts.filter(([n]) => n).map(([n, what]) => `${n} ${what}`).join(", ")}`
    : "No Supreme Court citations found";
  $("caution").textContent = sorted.length ? "“Nothing found” doesn't mean a decision is still good law. See the notes below." : "This page looks for citations such as 347 U.S. 483, 347 US 483, 74 S. Ct. 686 or 1 Cranch 137.";
  const fine = sorted.filter((x) => x.said.level === "fine");
  const rest = sorted.filter((x) => x.said.level !== "fine");
  $("cards").replaceChildren(...rest.map(card));
  if (fine.length) {
    const box = element("details", { open: !rest.length }, element("summary", { textContent: `${fine.length} found, with no overruling in our list` }), ...fine.map(card));
    $("cards").append(box);
  }
  const parts2 = [];
  let at = 0;
  results.forEach((x, i) => {
    const entry = entryOf[i];
    parts2.push(text.slice(at, x.start), element("mark", { id: `mark-${i}`, className: entry.said.level, title: entry.said.heading, textContent: text.slice(x.start, x.end) }));
    at = x.end;
  });
  parts2.push(text.slice(at));
  $("document").replaceChildren(...parts2);
  $("results").hidden = false;
  $("summary").focus({ preventScroll: true });
  $("results").scrollIntoView({ block: "start" });
}

const LITTLE = 200; // characters on a page. Courts stamp about a hundred on every page, also on scans.

async function readPdf(file) {
  const pdfjs = await import("./vendor/pdf.min.mjs");
  pdfjs.GlobalWorkerOptions.workerSrc = new URL("./vendor/pdf.worker.min.mjs", import.meta.url).href;
  const pdf = await pdfjs.getDocument({ data: await file.arrayBuffer() }).promise;
  const pages = [];
  for (let n = 1; n <= pdf.numPages; n++) {
    $("message").textContent = `Reading page ${n} of ${pdf.numPages}…`;
    const { items } = await (await pdf.getPage(n)).getTextContent();
    pages.push(items.map((x) => x.str + (x.hasEOL ? "\n" : "")).join(""));
  }
  const empty = pages.filter((x) => x.replace(/\s+/g, " ").length < LITTLE).length;
  const note = empty === pages.length ? "This PDF seems to be a scan without text. This page can't read pictures of pages."
    : empty ? `${empty} of ${pages.length} pages have hardly any text. If they are scans, their citations were not read.` : "";
  return [pages.join("\n\n"), note];
}

$("check").addEventListener("click", () => show($("text").value));
$("example").addEventListener("click", async () => {
  $("text").value = EXAMPLE;
  await ready;
  if (data) show(EXAMPLE);
});
$("file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file) return;
  $("results").hidden = true; // those of an earlier text
  try {
    const [text, note] = /\.pdf$/i.test(file.name) || file.type === "application/pdf" ? await readPdf(file) : [await file.text(), ""];
    $("text").value = text;
    $("message").textContent = text.trim() ? note : note || "This file has no text.";
    await ready;
    if (data && text.trim()) show(text);
  } catch {
    $("message").textContent = "This file could not be read. Try copying its text instead.";
  }
});

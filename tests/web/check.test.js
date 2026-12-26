import assert from "node:assert/strict";
import { test } from "node:test";

import { check, checkText, findCitations, load, nameBefore, sameName } from "../../web/check.js";

// Invented decisions in volumes that could exist, and one real pair.
const CASES = `1 5|1791-02-01||Alpha v. Beta
5 137|1803-02-24|2L60|Marbury v. Madison
163 537|1896-05-18|16S1138 41L256|Plessy v. Ferguson
347 483|1954-05-17|74S686 98L873|Brown v. Board of Education
500 100|1991-03-04|111S2000|Gamma Co. v. Delta
500 100|1991-03-04||United States v. Epsilon
|2020-07-24|140S2603|Zeta v. Eta
`;
const OVERRULED = [
  { cite: "499 U.S. 7", name: "Theta v. Iota", decided: 1990, by: "Gamma Co. v. Delta", by_cite: "500 U.S. 100", year: 1991, part: true, source: "table" },
  { cite: "163 U.S. 537", name: "Plessy v. Ferguson", decided: 1896, by: "Brown v. Board of Education", by_cite: "347 U.S. 483", year: 1954, part: false, source: "notice" },
];
const data = load(CASES, "500 900 1 1 3\n", OVERRULED);
const one = (text) => checkText(text, data)[0];

test("an overruled decision is flagged with the decision that did it", () => {
  const x = one("Under Plessy v. Ferguson, 163 U.S. 537 (1896), this is allowed.");
  assert.equal(x.result.status, "overruled");
  assert.equal(x.result.cases[0].records[0].by_cite, "347 U.S. 483");
  assert.equal(x.name, "Plessy v. Ferguson");
});

test("an overruled decision is flagged even if the case data lacks it", () => {
  const x = one("Theta v. Iota, 499 U.S. 7 (1990)");
  assert.deepEqual([x.result.status, x.result.cases[0].name, x.result.problems], ["overruled", "Theta v. Iota", []]);
  assert.equal(one("Smith v. Jones, 499 U.S. 7 (1990)").result.status, "other name");
});

test("parallel citations are one entry", () => {
  const found = checkText("Brown v. Board of Education, 347 U.S. 483, 495, 74 S. Ct. 686, 98 L. Ed. 873 (1954).", data);
  assert.equal(found.length, 1);
  assert.equal(found[0].cites.length, 3);
  assert.deepEqual([found[0].result.status, found[0].result.problems, found[0].year], ["found", [], 1954]);
});

test("a citation nobody can find", () => {
  assert.equal(one("Smith v. Jones, 347 U.S. 999 (1954)").result.status, "not found");
  assert.equal(one("Smith v. Jones, 347 U.S. 490 (1954)").result.status, "not found");
});

test("the wrong name, the wrong year, and a parallel citation of another decision", () => {
  assert.equal(one("Smith v. Jones, 347 U.S. 483 (1954)").result.status, "other name");
  assert.deepEqual(one("Brown v. Board of Education, 347 U.S. 483 (1964)").result.problems, ["year"]);
  assert.deepEqual(one("Brown v. Board of Education, 347 U.S. 483, 16 S. Ct. 1138 (1954)").result.problems, ["parallel"]);
});

test("the year is not taken from the next sentence", () => {
  const years = (text) => checkText(text, data).map((x) => x.year);
  assert.deepEqual(years("See 347 U.S. 483. Plessy v. Ferguson, 163 U.S. 537 (1896)."), [null, 1896]);
  assert.deepEqual(years("See 347 U.S. 483. Congress (1964) acted."), [null]);
  assert.deepEqual(years("347 U.S. 483, 495, n. 11 (1954); 163 U.S. 537 (CA2 1896)"), [1954, 1896]);
});

test("a page inside the decision that is named", () => {
  const x = one("Brown v. Board of Education, 347 U.S. 490 (1954)");
  assert.deepEqual([x.result.status, x.result.cases[0].us], ["inside", "347 U.S. 483"]);
});

test("two decisions on one page are told apart by name", () => {
  assert.equal(one("United States v. Epsilon, 500 U.S. 100").result.cases[0].name, "United States v. Epsilon");
  assert.equal(one("Gamma Co. v. Delta, 500 U. S. 100").result.cases[0].name, "Gamma Co. v. Delta");
});

test("without a name, a shared page points to the overruled decision", () => {
  const list = [{ ...OVERRULED[0], cite: "500 U.S. 100", name: "United States v. Epsilon" }];
  const [x] = checkText("See 500 U.S. 100.", load(CASES, "", list));
  assert.deepEqual([x.result.status, x.result.cases[0].name, x.result.problems], ["overruled", "United States v. Epsilon", ["shared"]]);
  assert.equal(checkText("See Gamma Co. v. Delta, 500 U.S. 100.", load(CASES, "", list))[0].result.status, "found");
});

test("orders, blank pages and volumes after the collection", () => {
  assert.equal(one("Smith v. Jones, 500 U.S. 905 (1991)").result.status, "order");
  assert.equal(one("Smith v. Jones, 580 U.S. 951 (2016)").result.status, "maybe order");
  assert.equal(one("Smith v. Jones, 580 U.S. 51 (2016)").result.status, "not found");
  assert.equal(one("Smith v. Jones, 592 U.S. 5 (2021)").result.status, "after the end");
  assert.equal(one("Smith v. Jones, 590 U.S. ___ (2020)").result.status, "no page");
  assert.equal(one("Zeta v. Eta, 140 S. Ct. 2603 (2020)").result.status, "found");
  assert.equal(one("Smith v. Jones, 141 S. Ct. 9999 (2020)").result.status, "unknown reporter page");
});

test("early reporters", () => {
  for (const text of ["Marbury v. Madison, 5 U.S. (1 Cranch) 137 (1803)", "Marbury v. Madison, 1 Cranch 137", "Marbury v. Madison, 1 Cranch 137, 2 L. Ed. 60 (1803)"]) {
    const found = checkText(text, data);
    assert.deepEqual([found.length, found[0].result.status, found[0].result.cases[0]?.us], [1, "found", "5 U.S. 137"], text);
  }
});

test("a short form belongs to the full citation before it", () => {
  const found = checkText("Plessy v. Ferguson, 163 U.S. 537 (1896). Later: 163 U.S., at 551, and 200 U. S. at 5.", data);
  assert.deepEqual(found.map((x) => [x.result.status, x.of]), [["overruled", undefined], ["short", 0], ["short", undefined]]);
});

test("a short form without a full citation still tells what became of the decision", () => {
  const [x] = checkText("As Plessy says, 163 U.S. at 551, this is so.", data);
  assert.deepEqual([x.result.status, x.of, x.result.cases[0].name, x.result.cases[0].records.length], ["short", undefined, "Plessy v. Ferguson", 1]);
  assert.deepEqual(checkText("500 U.S., at 901, 74 S. Ct. at 690, 600 U.S. at 5", data).map((x) => x.result.cases), [[], [], []]);
});

test("a wrong page or name does not hide an overruling", () => {
  const inside = one("Plessy v. Ferguson, 163 U.S. 551 (1896)").result;
  assert.deepEqual([inside.status, inside.cases[0].records[0].year], ["inside", 1954]);
  const other = one("Smith v. Jones, 163 U.S. 537 (1896)").result;
  assert.deepEqual([other.status, other.cases[0].records[0].year], ["other name", 1954]);
});

test("a citation without a name says so", () => {
  assert.deepEqual(one("See 347 U.S. 483.").result.problems, ["no name"]);
  assert.deepEqual(one("See 163 U.S. 537.").result, { ...one("Plessy v. Ferguson, 163 U.S. 537").result, problems: ["no name"] });
});

test("a citation without a name may rely on one that has it, but only on the same decision", () => {
  const problems = (text) => checkText(text, data).map((x) => x.result.problems.join());
  assert.deepEqual(problems("Brown v. Board of Education, 347 U.S. 483 (1954). See 347 U.S. 483."), ["", ""]);
  // "Cmtys." is not known as a short form, so this name cannot be read.
  assert.deepEqual(problems("Harlow v. Westbrook Cmtys. Project, 347 U.S. 483 (1954). Brown v. Board of Education, 347 U.S. 483 (1954)."), ["no name", ""]);
  // Neither of these has a U.S. citation.
  const more = load(`${CASES}|2020-05-29|140S1613|Kappa v. Lambda\n`, "", []);
  const found = checkText("See 140 S. Ct. 1613 (2020). Zeta v. Eta, 140 S. Ct. 2603 (2020).", more);
  assert.deepEqual(found.map((x) => x.result.problems.join()), ["no name", ""]);
});

test("other ways to write a citation", () => {
  for (const text of ["347 US 483", "347 U. S. 483", "347 U.S. ____, 74 S Ct 686", "347 U.S. ––––, 74 S.Ct. 686", "347 U.S. ––––, ––––, 74 S. Ct. 686", "98 L Ed 873", "347\u00a0U.S.\n483"]) {
    const found = checkText(`Brown v. Board of Education, ${text} (1954)`, data);
    assert.deepEqual([found.length, found[0].result.status, found[0].result.problems], [1, "found", []], text);
  }
});

test("things that are not citations of decisions", () => {
  for (const text of ["42 U.S.C. § 1983", "42 U. S. C. 1983", "28 U.S. Code 1331", "410 F. Supp. 113", "He paid 5 U.S. dollars", "42 USC 1983", "He paid 500 USD 20 times", "in 40 US states", "At mile 132 US 26 closes", "17 USPQ 5", "35 How many"]) {
    assert.equal(findCitations(text).length, 0, text);
  }
});

test("names in front of a citation", () => {
  const cases = {
    "The Court agreed. See Brown v. Board of Education, ": "Brown v. Board of Education",
    "He sued the Government. Smith v. Jones, ": "Smith v. Jones",
    "See also Beta Bros. Co. v. Baker, ": "Beta Bros. Co. v. Baker",
    "But cf. In re Winship, ": "In re Winship",
    "Mr. Justice Black wrote this in ": "",
    "NLRB v. Jones & Laughlin Steel Corp., ": "NLRB v. Jones & Laughlin Steel Corp.",
    "It is settled. Fed- eral Election Comm'n v. Ted Cruz for Sen-\nate, ": "Federal Election Comm'n v. Ted Cruz for Senate",
    "Miranda v. Arizona, 384 U.S. 436 (1966); Ex parte Nobody, ": "Ex parte Nobody",
    "Brown v. Board was settled. In re Winship, ": "In re Winship",
    "As a matter of law, ": "",
    "Harlow v. Westbrook Servs. Corp., ": "Harlow v. Westbrook Servs. Corp.",
    "Harlow Transp. Distrib. Co. v. Dep't of Envtl. Prot., ": "Harlow Transp. Distrib. Co. v. Dep't of Envtl. Prot.",
    "Smith v. Jones was decided. Brown, ": "",
    "In Chicago, B. & Q. R. Co. v. Chicago, ": "Chicago, B. & Q. R. Co. v. Chicago",
  };
  for (const [text, name] of Object.entries(cases)) assert.equal(nameBefore(text, text.length), name);
});

test("names are compared party by party", () => {
  const cases = [
    ["Brown v. Bd. of Educ.", "Brown v. Board of Education", "both"],
    ["U.S. v. Epsilon", "United States v. Epsilon", "both"],
    ["NLRB v. Canning", "Nat'l Labor Relations Bd. v. Canning", "both"],
    ["United States v. Smith", "United States v. Jones", "one"],
    ["Smith v. Board of Education", "Brown v. Board of Education", "one"],
    ["Smith v. Jones", "Brown v. Board of Education", "none"],
    ["Chafn v. Chafn", "Chafin v. Chafin", "both"],
    ["McCulloch v. Maryland", "M'culloch v. State of Maryland", "both"],
    ["NBC v. United States", "National Broadcasting Co. v. United States", "both"],
    ["Briggs v. Pa. R.R.", "Briggs v. Pennsylvania Railroad", "both"],
    ["Smith v. N.Y. Cent. R.R. Co.", "Smith v. New York Central Railroad Company", "both"],
    ["Chevron v. NRDC", "Chevron U.S.A. Inc. v. Natural Resources Defense Council, Inc.", "both"],
    ["Smith v. Alpha Servs. Corp.", "Smith v. Alpha Services Corporation", "both"],
    ["Smith v. Envtl. Prods. Co.", "Smith v. Environmental Products Co.", "both"],
    ["In re Winship", "In Re WINSHIP", "both"],
  ];
  for (const [a, b, how] of cases) assert.equal(sameName(a, b), how, `${a} / ${b}`);
});

test("half a name is a warning", () => {
  assert.deepEqual(one("Smith v. Board of Education, 347 U.S. 483 (1954)").result.problems, ["name"]);
});

test("a long odd text is not slow", () => {
  const start = performance.now();
  checkText("A. B. Co. of the ".repeat(20000) + "v. X, 347 U.S. 483 " + "347 U.S. ".repeat(20000), data);
  assert.ok(performance.now() - start < 1500);
});

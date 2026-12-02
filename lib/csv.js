// Column type inference for uploaded tables: numeric columns, ID columns, label candidates
// and class counts.

// ---- ID column detection ----
// Normalized column names that usually hold sample or patient identifiers.
const ID_NAME_HINTS = [
  "id", "index", "idx", "no", "num", "number", "row", "rowname", "rownames",
  "sample", "samples", "sampleid", "samplename", "specimen",
  "subject", "subjectid", "patient", "patientid",
  "case", "caseid", "name", "code", "barcode", "accession", "stt",
  "pid", "nr", "patientnr", "patientno", "samplenr", "sampleno", "subjectnr", "subjectno", "recordid", "record",
];

// Names ending in "id", "nr" or "no" after a separator, e.g. "sample_id".
const ID_SUFFIX = /[\s._-](id|nr|no)$/i;

// True when a column looks like an identifier: by its name, or as a numeric counter of
// unique consecutive integers (first column, or sorted with at least 20 rows).
function looksLikeId(m, position, n) {
  const nameSaysId = ID_NAME_HINTS.includes(
    m.col.trim().toLowerCase().replace(/[\s._-]/g, "")
  );
  if (nameSaysId || ID_SUFFIX.test(m.col.trim())) return true;
  if (!m.numeric || n === 0) return false;
  if (m.nDistinct !== n) return false;
  if (!m.counter) return false;

  return position === 0 || (m.sorted && n >= 20);
}

// Max distinct values kept per column for label pickers.
const DISTINCT_KEEP = 50;

// ---- Dataset inference ----
// Scans every column once and returns per-column metadata, ID columns, label candidates,
// numeric feature columns, binary numeric columns and the numeric values per column.
export function inferDataset(columns, records) {
  const n = records.length;

  const values = new Map();
  const meta = columns.map((col, ci) => {
    let nonNull = 0, allNum = true;
    const set = new Set();
    const arr = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const v = records[i][col];
      if (v === null || v === undefined) { arr[i] = NaN; continue; }
      nonNull += 1;
      if (typeof v !== "number") allNum = false;
      else arr[i] = v;
      set.add(v);
    }
    const numeric = nonNull > 0 && allNum;
    if (numeric) values.set(col, arr);

    const strs = numeric ? null : new Set(Array.from(set, String));
    const nDistinct = numeric ? set.size : strs.size;
    const distinct = ci === 0 || nDistinct <= DISTINCT_KEEP ? Array.from(strs || Array.from(set, String)) : null;

    let counter = false, sorted = false, whole = false;
    if (numeric) { whole = true; for (let i = 0; i < n; i++) { const v = arr[i]; if (v === v && !Number.isInteger(v)) { whole = false; break; } } }
    if (numeric && nDistinct === n && n > 0) {
      let lo = Infinity, hi = -Infinity, whole = true, inc = true;
      for (let i = 0; i < n; i++) { const v = arr[i]; if (!Number.isInteger(v)) { whole = false; break; } lo = Math.min(lo, v); hi = Math.max(hi, v); if (i && v <= arr[i - 1]) inc = false; }
      counter = whole && hi - lo + 1 === n;
      sorted = counter && inc;
    }
    return { col, numeric, whole, nDistinct, distinct, nMissing: n - nonNull, counter, sorted };
  });

  const idCols = meta.filter((m, i) => looksLikeId(m, i, n)).map((m) => m.col);

  const labelCandidates = meta
    .filter((m) => m.nDistinct >= 2 && m.nDistinct < n
      && (!m.numeric || m.nDistinct <= 20 || (m.whole && !m.counter && m.nDistinct <= 50 && m.nDistinct * 2 <= n)))
    .map((m) => m.col);
  const numericCols = meta
    .filter((m) => m.numeric && !idCols.includes(m.col))
    .map((m) => m.col);
  const nonContinuous = meta
    .filter((m) => m.numeric && m.nDistinct <= 2 && !idCols.includes(m.col))
    .map((m) => m.col);

  const numericColsAll = meta.filter((m) => m.numeric).map((m) => m.col);
  return { meta, labelCandidates, numericCols, numericColsAll, idCols,
           nonContinuous, nSamples: n, values };
}

export function classCounts(records, labelCol) {
  const counts = {};
  records.forEach((r) => {
    const v = r[labelCol];
    if (v === null || v === undefined) return;
    const k = String(v);
    counts[k] = (counts[k] || 0) + 1;
  });
  return counts;
}

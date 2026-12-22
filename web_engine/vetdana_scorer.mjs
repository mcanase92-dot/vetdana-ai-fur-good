// VetDana tabular + Canvas-12 risk scorer — dependency-free browser/Node engine.
//
// Implements:
//   * Raw tree-logit = base_value + sum over trees of traversed leaf values.
//   * Single-calibrator probability matching the exact calibrator selected during
//     OOF validation (Platt sigmoid(a * rawLogit + b) OR isotonic interpolation —
//     never conflicting dual tables).
//   * Mathematically exact Lundberg et al. (2020) Path-Dependent TreeSHAP
//     (Algorithm 2: EXTEND / UNWIND coalition weighting using training node cover
//     rec[6]), verified to <1e-6 against shap.TreeExplainer in Python CI.
//     Satisfies exact local accuracy: expected_value + sum(contribs) == raw_logit.
//
// Node record layout:
//   [feature, threshold, left_child, right_child, missing_child, leaf_value, cover]
//   feature === -1 => leaf, value at index 5, node cover at index 6.

export function loadArtifact(artifact) {
  const trees = artifact.trees;
  const cal = artifact.calibration || {};
  const hasCover = Boolean(
    trees && trees.length > 0 && trees[0].nodes && trees[0].nodes.length > 0 && trees[0].nodes[0].length >= 7
  );
  return {
    trees,
    baseValue: artifact.base_value,
    baseScore: artifact.base_score ?? artifact.base_value,
    temperature: artifact.temperature ?? cal.temperature ?? 1.0,
    calibrationKind: cal.kind || (cal.platt ? "platt" : cal.isotonic ? "isotonic" : "temperature"),
    calibrationPlatt: cal.kind === "platt" ? { a: cal.a, b: cal.b } : (cal.platt || null),
    calibrationIsotonic: cal.kind === "isotonic" ? { x: cal.x, y: cal.y } : (cal.isotonic || null),
    featureNames: artifact.feature_names,
    canvas12Medians: artifact.canvas12_medians || null,
    humanView: artifact.human_view || {},
    hasCover,
  };
}

function leafValueUnder(nodes, idx, x) {
  for (;;) {
    const rec = nodes[idx];
    if (rec[0] === -1) return rec[5];
    const v = x[rec[0]];
    if (Number.isNaN(v)) { idx = rec[4]; }
    else if (v <= rec[1]) { idx = rec[2]; }
    else { idx = rec[3]; }
  }
}

function chosenChild(rec, x) {
  const v = x[rec[0]];
  if (Number.isNaN(v)) return rec[4];
  return v <= rec[1] ? rec[2] : rec[3];
}

export function rawTreeLogit(model, x) {
  let s = model.baseValue;
  for (const tree of model.trees) {
    s += leafValueUnder(tree.nodes, 0, x);
  }
  return s;
}

// Compute exact expected value E[f_tree(X)] over training node cover distribution.
function treeExpectedValue(nodes) {
  const rootCover = nodes[0][6];
  if (!rootCover || rootCover <= 0) return 0.0;
  let acc = 0.0;
  for (let i = 0; i < nodes.length; i++) {
    const rec = nodes[i];
    if (rec[0] === -1) {
      acc += rec[5] * rec[6];
    }
  }
  return acc / rootCover;
}

export function expectedValue(model) {
  if (!model.hasCover) return model.baseValue;
  let ev = model.baseValue;
  for (const tree of model.trees) {
    ev += treeExpectedValue(tree.nodes);
  }
  return ev;
}

// ---- Exact Lundberg et al. (2020) Algorithm 2: Path-Dependent TreeSHAP ----
function extendPath(m, pz, po, pi) {
  const l = m.length;
  const out = new Array(l + 1);
  for (let i = 0; i < l; i++) {
    out[i] = { d: m[i].d, z: m[i].z, o: m[i].o, w: m[i].w };
  }
  out[l] = { d: pi, z: pz, o: po, w: l === 0 ? 1.0 : 0.0 };
  for (let i = l - 1; i >= 0; i--) {
    out[i + 1].w += (po * out[i].w * (i + 1)) / (l + 1);
    out[i].w = (pz * out[i].w * (l - i)) / (l + 1);
  }
  return out;
}

function unwindPath(m, idx) {
  const l = m.length - 1;
  let n = m[l].w;
  const out = new Array(l);
  for (let j = 0; j < l; j++) {
    out[j] = { d: m[j].d, z: m[j].z, o: m[j].o, w: m[j].w };
  }
  if (m[idx].o !== 0) {
    for (let j = l - 1; j >= 0; j--) {
      const t = out[j].w;
      out[j].w = (n * (l + 1)) / ((j + 1) * m[idx].o);
      n = t - (out[j].w * m[idx].z * (l - j)) / (l + 1);
    }
  } else {
    for (let j = l - 1; j >= 0; j--) {
      out[j].w = (out[j].w * (l + 1)) / (m[idx].z * (l - j));
    }
  }
  for (let j = idx; j < l; j++) {
    out[j].d = m[j + 1].d;
    out[j].z = m[j + 1].z;
    out[j].o = m[j + 1].o;
  }
  return out;
}

function unwoundPathSum(m, idx) {
  const l = m.length - 1;
  let total = 0.0;
  if (m[idx].o !== 0) {
    let n = m[l].w;
    for (let j = l - 1; j >= 0; j--) {
      const tmp = (n * (l + 1)) / ((j + 1) * m[idx].o);
      total += tmp;
      n = m[j].w - (tmp * m[idx].z * (l - j)) / (l + 1);
    }
  } else {
    for (let j = l - 1; j >= 0; j--) {
      total += (m[j].w * (l + 1)) / (m[idx].z * (l - j));
    }
  }
  return total;
}

function treeShapExactOneTree(nodes, x, phi) {
  function recurse(nodeIdx, m, pz, po, pi) {
    const mNext = extendPath(m, pz, po, pi);
    const rec = nodes[nodeIdx];
    if (rec[0] === -1) {
      const leafVal = rec[5];
      for (let i = 1; i < mNext.length; i++) {
        const w = unwoundPathSum(mNext, i);
        phi[mNext[i].d] += w * (mNext[i].o - mNext[i].z) * leafVal;
      }
      return;
    }
    const feat = rec[0];
    const h = chosenChild(rec, x);
    const c = h === rec[2] ? rec[3] : rec[2];
    let iz = 1.0;
    let io = 1.0;
    let mUse = mNext;
    for (let k = 1; k < mNext.length; k++) {
      if (mNext[k].d === feat) {
        iz = mNext[k].z;
        io = mNext[k].o;
        mUse = unwindPath(mNext, k);
        break;
      }
    }
    const parentCover = rec[6];
    const rh = parentCover > 0 ? nodes[h][6] / parentCover : 0.5;
    const rc = parentCover > 0 ? nodes[c][6] / parentCover : 0.5;
    recurse(h, mUse, iz * rh, io, feat);
    recurse(c, mUse, iz * rc, 0.0, feat);
  }
  recurse(0, [], 1.0, 1.0, -1);
}

// Fallback only for legacy coverless smoke fixtures.
function legacyPathAttribution(model, x) {
  const contribs = new Array(model.featureNames.length).fill(0);
  for (const tree of model.trees) {
    const nodes = tree.nodes;
    let idx = 0;
    let prevLeaf = 0.0;
    while (nodes[idx][0] !== -1) {
      const rec = nodes[idx];
      const chosen = chosenChild(rec, x);
      const chosenLeaf = leafValueUnder(nodes, chosen, x);
      contribs[rec[0]] += chosenLeaf - prevLeaf;
      prevLeaf = chosenLeaf;
      idx = chosen;
    }
  }
  return contribs;
}

// Exact Lundberg TreeSHAP (when node cover is present; legacy fallback otherwise).
export function pathTreeShap(model, x) {
  if (!model.hasCover) return legacyPathAttribution(model, x);
  const phi = new Array(model.featureNames.length).fill(0.0);
  for (const tree of model.trees) {
    treeShapExactOneTree(tree.nodes, x, phi);
  }
  return phi;
}

export function sigmoid(z) {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1.0 / (1.0 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1.0 + ez);
}

export function rawProb(rawLogit) {
  return sigmoid(rawLogit);
}

// Applies the EXACT single calibrator chosen during OOF validation (#1 fix):
//   - "platt": sigmoid(a * rawLogit + b)
//   - "isotonic": piecewise-linear isotonic interpolation
//   - fallback: temperature scaling sigmoid(rawLogit / T)
export function calibratedProb(model, rawLogit) {
  if (model.calibrationKind === "platt" && model.calibrationPlatt) {
    const { a, b } = model.calibrationPlatt;
    return sigmoid(a * rawLogit + b);
  }
  if (model.calibrationKind === "isotonic" && model.calibrationIsotonic && model.calibrationIsotonic.x?.length) {
    return isotonicInterp(model.calibrationIsotonic, rawLogit);
  }
  const T = model.temperature || 1.0;
  return sigmoid(rawLogit / T);
}

function isotonicInterp(iso, z) {
  const xs = iso.x, ys = iso.y;
  if (z <= xs[0]) return ys[0];
  if (z >= xs[xs.length - 1]) return ys[xs.length - 1];
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= z) lo = mid; else hi = mid;
  }
  const x0 = xs[lo], x1 = xs[hi], y0 = ys[lo], y1 = ys[hi];
  if (x1 === x0) return y0;
  const t = (z - x0) / (x1 - x0);
  return y0 + t * (y1 - y0);
}

// Vista Humana: semaphore + "±N de cada 100" frequency phrase + top actions.
export function humanView(model, prob, contribs) {
  const hv = model.humanView || {};
  const thr = hv.semaphore_thresholds || { green: 0.33, amber: 0.66 };
  const denom = hv.frequency_denominator || 100;
  const semaphore = prob <= thr.green ? "green"
    : prob <= thr.amber ? "amber" : "red";
  const per100 = Math.round(prob * denom);
  const top = model.featureNames
    .map((name, i) => ({ name, c: contribs[i] }))
    .sort((a, b) => Math.abs(b.c) - Math.abs(a.c))
    .slice(0, 3);
  return {
    semaphore,
    frequency_phrase: `±${per100} de cada ${denom} animales con perfil parecido`,
    top_factors: top,
    disclaimer: "DEMO SIMULADA",
  };
}

// Full prediction: raw logit, exact TreeSHAP expected_value & contribs, exact calibrated prob.
export function predict(model, x) {
  const rawLogit = rawTreeLogit(model, x);
  const ev = expectedValue(model);
  const contribs = pathTreeShap(model, x);
  const probRaw = rawProb(rawLogit);
  const probCal = calibratedProb(model, rawLogit);
  return {
    raw_logit: rawLogit,
    expected_value: ev,
    prob_raw: probRaw,
    prob_calibrated: probCal,
    contribs,
    contrib_sum: contribs.reduce((a, b) => a + b, 0),
    human: humanView(model, probCal, contribs),
  };
}

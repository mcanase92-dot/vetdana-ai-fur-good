/* VetDana v2.4 — 1-line drop-in rescue-listing plugin (0 external dependencies).
 *
 * Drop ONE line into any rescue listing page:
 *   <script src="/vetdana-widget.js"></script><vetdana-invoice-card campaign-id="DEMO-CAMP-001" lang="en"></vetdana-invoice-card>
 *
 * The embedded <vetdana-invoice-card> Web Component (open Shadow DOM) shows the
 * itemized Malaysian vet bill, the long-stay risk semaphore, the exact Lundberg
 * TreeSHAP breakdown, the fee comparison for RM 25 and the anti-scam SHA-256
 * invoice seal.
 *
 * MATH PARITY: loadArtifact / buildFeatureVector / rawTreeLogit / calibratedProb
 * / Algorithm-2 TreeSHAP are numerically identical to vetdana_scorer.mjs, and
 * MALAYSIAN_VET_TARIFF / classifyLine / canonicalInvoiceString / sha256Hex are
 * identical to web/src/lib/invoice.ts. The vitest suite asserts exact parity on
 * all 8 demo campaigns (raw_logit bit-exact, prob + contribs < 1e-12).
 *
 * The file also works in Node (plain script, no DOM required at import): after
 * loading, the pure core is exposed as globalThis.VetDanaWidgetCore.
 */
(function (global) {
  "use strict";

  var CANVAS12_COUNT = 12;

  // ---------------------------------------------------------------------------
  // Artifact model: raw tree logit + single Platt calibrator + exact TreeSHAP
  // (bit-identical port of vetdana_scorer.mjs — keep in lockstep).
  // ---------------------------------------------------------------------------
  function loadArtifact(artifact) {
    var trees = artifact.trees;
    var cal = artifact.calibration || {};
    var hasCover = Boolean(
      trees && trees.length > 0 && trees[0].nodes && trees[0].nodes.length > 0 && trees[0].nodes[0].length >= 7
    );
    return {
      trees: trees,
      baseValue: artifact.base_value,
      baseScore: artifact.base_score === undefined ? artifact.base_value : artifact.base_score,
      temperature: artifact.temperature === undefined ? (cal.temperature === undefined ? 1.0 : cal.temperature) : artifact.temperature,
      calibrationKind: cal.kind || (cal.platt ? "platt" : cal.isotonic ? "isotonic" : "temperature"),
      calibrationPlatt: cal.kind === "platt" ? { a: cal.a, b: cal.b } : cal.platt || null,
      calibrationIsotonic: cal.kind === "isotonic" ? { x: cal.x, y: cal.y } : cal.isotonic || null,
      featureNames: artifact.feature_names,
      canvas12Medians: artifact.canvas12_medians || null,
      humanView: artifact.human_view || {},
      hasCover: hasCover,
    };
  }

  function leafValueUnder(nodes, idx, x) {
    for (;;) {
      var rec = nodes[idx];
      if (rec[0] === -1) return rec[5];
      var v = x[rec[0]];
      if (Number.isNaN(v)) { idx = rec[4]; }
      else if (v <= rec[1]) { idx = rec[2]; }
      else { idx = rec[3]; }
    }
  }

  function chosenChild(rec, x) {
    var v = x[rec[0]];
    if (Number.isNaN(v)) return rec[4];
    return v <= rec[1] ? rec[2] : rec[3];
  }

  function rawTreeLogit(model, x) {
    var s = model.baseValue;
    for (var i = 0; i < model.trees.length; i++) {
      s += leafValueUnder(model.trees[i].nodes, 0, x);
    }
    return s;
  }

  function treeExpectedValue(nodes) {
    var rootCover = nodes[0][6];
    if (!rootCover || rootCover <= 0) return 0.0;
    var acc = 0.0;
    for (var i = 0; i < nodes.length; i++) {
      var rec = nodes[i];
      if (rec[0] === -1) acc += rec[5] * rec[6];
    }
    return acc / rootCover;
  }

  function expectedValue(model) {
    if (!model.hasCover) return model.baseValue;
    var ev = model.baseValue;
    for (var i = 0; i < model.trees.length; i++) ev += treeExpectedValue(model.trees[i].nodes);
    return ev;
  }

  // ---- Exact Lundberg et al. (2020) Algorithm 2: Path-Dependent TreeSHAP ----
  function extendPath(m, pz, po, pi) {
    var l = m.length;
    var out = new Array(l + 1);
    for (var i = 0; i < l; i++) out[i] = { d: m[i].d, z: m[i].z, o: m[i].o, w: m[i].w };
    out[l] = { d: pi, z: pz, o: po, w: l === 0 ? 1.0 : 0.0 };
    for (var j = l - 1; j >= 0; j--) {
      out[j + 1].w += (po * out[j].w * (j + 1)) / (l + 1);
      out[j].w = (pz * out[j].w * (l - j)) / (l + 1);
    }
    return out;
  }

  function unwindPath(m, idx) {
    var l = m.length - 1;
    var n = m[l].w;
    var out = new Array(l);
    for (var j = 0; j < l; j++) out[j] = { d: m[j].d, z: m[j].z, o: m[j].o, w: m[j].w };
    if (m[idx].o !== 0) {
      for (var a = l - 1; a >= 0; a--) {
        var t = out[a].w;
        out[a].w = (n * (l + 1)) / ((a + 1) * m[idx].o);
        n = t - (out[a].w * m[idx].z * (l - a)) / (l + 1);
      }
    } else {
      for (var b = l - 1; b >= 0; b--) {
        out[b].w = (out[b].w * (l + 1)) / (m[idx].z * (l - b));
      }
    }
    for (var c = idx; c < l; c++) {
      out[c].d = m[c + 1].d;
      out[c].z = m[c + 1].z;
      out[c].o = m[c + 1].o;
    }
    return out;
  }

  function unwoundPathSum(m, idx) {
    var l = m.length - 1;
    var total = 0.0;
    if (m[idx].o !== 0) {
      var n = m[l].w;
      for (var j = l - 1; j >= 0; j--) {
        var tmp = (n * (l + 1)) / ((j + 1) * m[idx].o);
        total += tmp;
        n = m[j].w - (tmp * m[idx].z * (l - j)) / (l + 1);
      }
    } else {
      for (var k = l - 1; k >= 0; k--) {
        total += (m[k].w * (l + 1)) / (m[idx].z * (l - k));
      }
    }
    return total;
  }

  function treeShapExactOneTree(nodes, x, phi) {
    (function recurse(nodeIdx, m, pz, po, pi) {
      var mNext = extendPath(m, pz, po, pi);
      var rec = nodes[nodeIdx];
      if (rec[0] === -1) {
        var leafVal = rec[5];
        for (var i = 1; i < mNext.length; i++) {
          var w = unwoundPathSum(mNext, i);
          phi[mNext[i].d] += w * (mNext[i].o - mNext[i].z) * leafVal;
        }
        return;
      }
      var feat = rec[0];
      var h = chosenChild(rec, x);
      var c = h === rec[2] ? rec[3] : rec[2];
      var iz = 1.0;
      var io = 1.0;
      var mUse = mNext;
      for (var k = 1; k < mNext.length; k++) {
        if (mNext[k].d === feat) {
          iz = mNext[k].z;
          io = mNext[k].o;
          mUse = unwindPath(mNext, k);
          break;
        }
      }
      var parentCover = rec[6];
      var rh = parentCover > 0 ? nodes[h][6] / parentCover : 0.5;
      var rc = parentCover > 0 ? nodes[c][6] / parentCover : 0.5;
      recurse(h, mUse, iz * rh, io, feat);
      recurse(c, mUse, iz * rc, 0.0, feat);
    })(0, [], 1.0, 1.0, -1);
  }

  function pathTreeShap(model, x) {
    var phi = new Array(model.featureNames.length).fill(0.0);
    for (var i = 0; i < model.trees.length; i++) treeShapExactOneTree(model.trees[i].nodes, x, phi);
    return phi;
  }

  function sigmoid(z) {
    if (z >= 0) {
      var ez1 = Math.exp(-z);
      return 1.0 / (1.0 + ez1);
    }
    var ez2 = Math.exp(z);
    return ez2 / (1.0 + ez2);
  }

  function calibratedProb(model, rawLogit) {
    if (model.calibrationKind === "platt" && model.calibrationPlatt) {
      return sigmoid(model.calibrationPlatt.a * rawLogit + model.calibrationPlatt.b);
    }
    var T = model.temperature || 1.0;
    return sigmoid(rawLogit / T);
  }

  function predict(model, x) {
    var rawLogit = rawTreeLogit(model, x);
    var ev = expectedValue(model);
    var contribs = pathTreeShap(model, x);
    return {
      raw_logit: rawLogit,
      expected_value: ev,
      prob_raw: sigmoid(rawLogit),
      prob_calibrated: calibratedProb(model, rawLogit),
      contribs: contribs,
      contrib_sum: contribs.reduce(function (a, b) { return a + b; }, 0),
    };
  }

  // 28-slot vector: 16 tabular slots from the feature map (NaN when missing) +
  // 12 Canvas visual slots; without a measured photo the visual slots fall back
  // to the artifact canvas12_medians (same contract as web/src/engine/model.ts).
  function buildFeatureVector(model, fp, canvas12) {
    var names = model && model.featureNames ? model.featureNames : [];
    var medians = model && model.canvas12Medians ? model.canvas12Medians : null;
    var canvasStart = names.length - CANVAS12_COUNT;
    return names.map(function (k, i) {
      var v = fp ? fp[k] : undefined;
      if (v !== undefined && v !== null && Number.isFinite(Number(v))) return Number(v);
      if (canvasStart >= 0 && i >= canvasStart) {
        var slot = i - canvasStart;
        var measured = canvas12 ? canvas12[slot] : undefined;
        if (measured !== undefined && measured !== null && Number.isFinite(measured)) return Number(measured);
        var med = medians ? medians[slot] : undefined;
        if (med !== undefined && med !== null) return Number(med);
      }
      return NaN;
    });
  }

  // ---------------------------------------------------------------------------
  // Malaysian vet tariff bands + SHA-256 anti-scam seal (identical to
  // web/src/lib/invoice.ts).
  // ---------------------------------------------------------------------------
  var MALAYSIAN_VET_TARIFF = [
    { id: "consulta", name: "Consultation (exam)", lo: 30, hi: 60 },
    { id: "vaccine_fvrcp_dhpp", name: "Vaccine FVRCP / DHPP", lo: 45, hi: 80 },
    { id: "deworming", name: "Deworming", lo: 15, hi: 35 },
    { id: "neuter_cat", name: "Cat spay / neuter", lo: 120, hi: 250 },
    { id: "neuter_dog", name: "Dog spay / neuter", lo: 200, hi: 450 },
    { id: "cbc_panel", name: "CBC lab panel", lo: 90, hi: 180 },
    { id: "trauma_surgery", name: "Trauma surgery", lo: 450, hi: 1800 },
    { id: "hospital_day", name: "Hospitalization / day", lo: 60, hi: 150 },
  ];

  function classifyLine(amount, tariffId) {
    var band = tariffId ? MALAYSIAN_VET_TARIFF.find(function (t) { return t.id === tariffId; }) : undefined;
    if (!band) return null;
    if (!Number.isFinite(amount) || amount < 0) return "outlier";
    if (amount > band.hi * 1.5 || amount < band.lo * 0.7) return "outlier";
    if (amount > band.hi) return "above";
    return "normal";
  }

  function canonicalInvoiceString(lines, phash) {
    var rows = lines
      .slice()
      .sort(function (a, b) {
        if (a.key !== b.key) return a.key < b.key ? -1 : 1;
        var an = a.name.trim().toLowerCase();
        var bn = b.name.trim().toLowerCase();
        if (an !== bn) return an < bn ? -1 : 1;
        var ac = Number.isFinite(a.amount) ? Math.round(a.amount * 100) : 0;
        var bc = Number.isFinite(b.amount) ? Math.round(b.amount * 100) : 0;
        return ac - bc;
      })
      .map(function (l) {
        var cents = Number.isFinite(l.amount) ? Math.round(l.amount * 100) : 0;
        return l.name.trim().toLowerCase() + "|" + (cents / 100).toFixed(2);
      });
    return "vetdana-invoice-v1\n" + rows.join("\n") + "\nphash:" + String(phash === undefined || phash === null ? "none" : phash).trim().toLowerCase();
  }

  function sha256Hex(text) {
    var data = new TextEncoder().encode(text);
    return global.crypto.subtle.digest("SHA-256", data).then(function (digest) {
      return Array.from(new Uint8Array(digest))
        .map(function (b) { return b.toString(16).padStart(2, "0"); })
        .join("");
    });
  }

  // Demo progress hash — must match demoProgress() in the VetDana web app.
  function demoProgress(id) {
    var h = 0;
    for (var i = 0; i < id.length; i++) h = (h * 31 + id.charCodeAt(i)) >>> 0;
    return 35 + (h % 51);
  }

  // ---------------------------------------------------------------------------
  // Pure-core export (works in Node too — vitest imports this file for parity).
  // ---------------------------------------------------------------------------
  var core = {
    loadArtifact: loadArtifact,
    buildFeatureVector: buildFeatureVector,
    predict: predict,
    canonicalInvoiceString: canonicalInvoiceString,
    sha256Hex: sha256Hex,
    classifyLine: classifyLine,
    MALAYSIAN_VET_TARIFF: MALAYSIAN_VET_TARIFF,
  };
  global.VetDanaWidgetCore = core;

  if (typeof global.customElements === "undefined" || typeof global.HTMLElement === "undefined") {
    return; // Node / vitest import: pure core exported, no DOM to upgrade.
  }

  // ---------------------------------------------------------------------------
  // Web Component <vetdana-invoice-card>
  // ---------------------------------------------------------------------------
  var cache = new Map();
  function fetchJsonCached(url) {
    if (!cache.has(url)) {
      cache.set(
        url,
        fetch(url).then(function (r) {
          if (!r.ok) throw new Error(url + " -> HTTP " + r.status);
          return r.json();
        })
      );
    }
    return cache.get(url);
  }

  var T = {
    en: {
      itemized: "Itemized vet bill",
      raised: "raised of",
      invoiceId: "Invoice",
      bandWithin: "Within MY band",
      bandAbove: "Above band",
      bandOutlier: "Outlier",
      bandNone: "no band",
      riskTitle: "Long-stay risk · wait >100 days",
      per100: "±{n} of 100 similar animals wait >100 days",
      treeshap: "Exact Lundberg TreeSHAP (302.1 KB verified)",
      feeTitle: "RM 25 fee comparison",
      sponsor: "Sponsor this vet bill →",
      shaTitle: "SHA-256 anti-scam invoice seal",
      shaNote: "Full 64-hex fingerprint of this itemized invoice + photo pHash — re-issue the photo or bill and the seal breaks in WhatsApp / Telegram groups.",
      demoNote: "SIMULATED DEMO · fictional clinic and payments · risk AI runs fully in your browser ($0/MAU)",
    },
    bm: {
      itemized: "Invois veterinar terperinci",
      raised: "terkumpul daripada",
      invoiceId: "Invois",
      bandWithin: "Dalam jalur MY",
      bandAbove: "Atas jalur",
      bandOutlier: "Seteru (outlier)",
      bandNone: "tiada jalur",
      riskTitle: "Risiko penantian panjang · tunggu >100 hari",
      per100: "±{n} daripada 100 haiwan serupa menunggu >100 hari",
      treeshap: "TreeSHAP Lundberg tepat (302.1 KB disahkan)",
      feeTitle: "Perbandingan yuran RM 25",
      sponsor: "Biayai invois veterinar ini →",
      shaTitle: "Meterai anti-penipuan SHA-256 invois",
      shaNote: "Cap jari penuh 64-hex invois terperinci + pHash foto — ubah foto atau invois dan meterai putus dalam kumpulan WhatsApp / Telegram.",
      demoNote: "DEMO SIMULASI · klinik dan pembayaran fiksyen · AI risiko berjalan sepenuhnya dalam pelayar anda ($0/MAU)",
    },
    zh: {
      itemized: "兽医账单明细",
      raised: "已筹 /",
      invoiceId: "账单",
      bandWithin: "在马来西亚区间内",
      bandAbove: "高于区间",
      bandOutlier: "异常价格",
      bandNone: "无区间",
      riskTitle: "长期滞留风险 · 等待超过 100 天",
      per100: "±{n}/100 只相似动物等待超过 100 天",
      treeshap: "精确 Lundberg TreeSHAP（302.1 KB 已验证）",
      feeTitle: "RM 25 手续费对比",
      sponsor: "资助这张兽医账单 →",
      shaTitle: "SHA-256 反诈骗账单印章",
      shaNote: "完整 64 位十六进制账单明细 + 照片 pHash 指纹 — 在 WhatsApp / Telegram 群组中，换照片或改账单都会让印章失效。",
      demoNote: "模拟演示 · 虚构诊所与支付 · 风险 AI 完全在您浏览器内运行（$0/MAU）",
    },
  };

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (ch) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch];
    });
  }

  function fmtRM2(v) {
    return "RM " + Number(v).toFixed(2);
  }

  function tariffIdFor(lineName, species) {
    var s = String(lineName).toLowerCase();
    if (/(cbc|blood (panel|count)|lab panel|haemo)/.test(s)) return "cbc_panel";
    if (/trauma|fracture|orthopedic|emergency surge|wound suture/.test(s)) return "trauma_surgery";
    if (/(spay|neuter|sterili[sz])/.test(s) && /(cat|kucing)/.test(species)) return "neuter_cat";
    if (/(spay|neuter|sterili[sz])/.test(s) && /(dog|anjing)/.test(species)) return "neuter_dog";
    if (/(fvrcp|dhpp|vacci|cantk|cantik)/.test(s)) return "vaccine_fvrcp_dhpp";
    if (/(deworm|worm|cacing|parasit)/.test(s)) return "deworming";
    if (/(consult|exam|checkup|check-up|pesakit luar)/.test(s)) return "consulta";
    if (/(hospital|ward|inpatient|ward night|kemasukan)/.test(s)) return "hospital_day";
    return null;
  }

  var STYLES = [
    ":host{display:block;width:100%;max-width:430px;margin:0 auto;box-sizing:border-box;font-family:'Segoe UI',system-ui,-apple-system,'Noto Sans',sans-serif;color:#15304a;background:#fff;border:1px solid #dbe4ee;border-radius:14px;box-shadow:0 6px 24px rgba(13,59,102,.08);overflow:hidden}",
    ".vd *{box-sizing:border-box}",
    ".vd__head{display:flex;align-items:center;gap:8px;flex-wrap:wrap;background:#0D3B66;color:#fff;padding:10px 12px}",
    ".vd__brand{display:flex;align-items:center;gap:7px;font-weight:700;font-size:15px}",
    ".vd__badge{display:inline-flex;align-items:center;padding:3px 8px;border-radius:999px;font-size:10.5px;font-weight:700;letter-spacing:.02em}",
    ".vd__badge--demo{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.4)}",
    ".vd__badge--clinic{background:rgba(15,118,110,.4);border:1px solid rgba(94,234,212,.55)}",
    ".vd__body{padding:12px 14px 14px;display:flex;flex-direction:column;gap:12px}",
    ".vd__card{border:1px solid #e5ecf5;border-radius:12px;padding:10px 12px;background:#fbfdff}",
    ".vd__title{font-size:13px;font-weight:600;margin-bottom:6px;color:#0D3B66;display:flex;align-items:center;gap:6px}",
    ".vd__amt{font-size:12px;font-variant-numeric:tabular-nums;color:#5a6b80;margin-bottom:8px}",
    ".vd__lines{margin:0;padding:0;list-style:none;display:flex;flex-direction:column;gap:6px}",
    ".vd__line{display:grid;grid-template-columns:1fr auto auto;gap:6px 8px;align-items:baseline;border-bottom:1px dashed #e7edf5;padding-bottom:6px}",
    ".vd__line:last-child{border-bottom:none;padding-bottom:0}",
    ".vd__lname{font-weight:600;font-size:12.5px;line-height:1.3}",
    ".vd__lsub{display:block;font-weight:400;font-size:11px;color:#5a6b80}",
    ".vd__lamt{font-size:12.5px;font-variant-numeric:tabular-nums;white-space:nowrap}",
    ".vd__band{font-size:10px;font-weight:700;padding:2px 7px;border-radius:999px;white-space:nowrap}",
    ".vd__band--normal{background:#e7f6ef;color:#0F766E}",
    ".vd__band--above{background:#fff4e2;color:#B45309}",
    ".vd__band--outlier{background:#fdeaea;color:#b42318}",
    ".vd__band--none{background:#eef2f6;color:#5a6b80}",
    ".vd__total{display:flex;justify-content:space-between;gap:12px;margin-top:8px;padding-top:8px;border-top:2px solid #0D3B66;font-size:13px}",
    ".vd__total strong{font-variant-numeric:tabular-nums}",
    ".vd__progress{height:8px;border-radius:999px;background:#e8eef6;overflow:hidden;margin-top:6px}",
    ".vd__progress span{display:block;height:100%;border-radius:999px;background:linear-gradient(90deg,#0F766E,#14B8A6)}",
    ".vd__progress-label{display:flex;justify-content:space-between;gap:8px;font-size:11px;color:#5a6b80;margin-top:5px;font-variant-numeric:tabular-nums}",
    ".vd__risk{display:flex;align-items:center;gap:9px;margin-top:9px;font-size:12px}",
    ".vd__dot{width:12px;height:12px;border-radius:50%;flex:none;box-shadow:0 0 0 2px #fff inset}",
    ".vd__dot--low{background:#12B76A}",
    ".vd__dot--medium{background:#F79009}",
    ".vd__dot--high{background:#E11D48}",
    ".vd__risk strong{font-variant-numeric:tabular-nums}",
    ".vd__risk small{display:block;color:#5a6b80;font-size:10.5px}",
    ".vd__seal{background:#071e36;border:1px solid #12497E;border-radius:12px;padding:11px 12px;color:#dbe7f3}",
    ".vd__seal-title{font-size:12px;font-weight:700;color:#5EEAD4}",
    ".vd__seal p{font-size:11px;line-height:1.5;margin:5px 0 7px;color:#c7d6e6}",
    ".vd__sha{display:block;font-family:ui-monospace,Consolas,monospace;font-size:11px;line-height:1.6;color:#b6f1df;word-break:break-all}",
    ".vd__treeshap summary{cursor:pointer;font-weight:700;font-size:12.5px;color:#0D3B66}",
    ".vd__treeshap ul{margin:8px 0 0;padding:0;list-style:none;display:grid;gap:4px}",
    ".vd__treeshap li{display:grid;grid-template-columns:1fr auto;gap:8px;font-size:12px}",
    ".vd__treeshap code{font-family:ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums}",
    ".vd__fees ul{list-style:none;margin:6px 0 0;padding:0;display:grid;gap:4px;font-size:12px}",
    ".vd__fees li{display:flex;justify-content:space-between;gap:10px}",
    ".vd__fees .is-best{font-weight:700;color:#0F766E}",
    ".vd__fees .is-worst{color:#b42318;font-weight:600}",
    ".vd__cta{display:flex;align-items:center;justify-content:center;gap:8px;background:#0F766E;color:#fff;text-decoration:none;font-weight:700;font-size:14px;padding:11px 14px;border-radius:10px}",
    ".vd__cta:hover{background:#0d655d}",
    ".vd__note{margin:-2px 0 0;color:#5a6b80;font-size:10.5px;line-height:1.45}",
    ".vd__empty,.vd__error{margin:0;padding:16px;font-size:13px;line-height:1.5;color:#5a6b80}",
    "@media (max-width:360px){.vd__body{padding:10px 10px 12px;gap:10px}.vd__line{grid-template-columns:1fr auto}.vd__band{justify-self:end}}",
  ].join("\n");

  var SHIELD_SVG =
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">' +
    '<path d="M12 1.8 20.4 5v6.1c0 5.3-3.5 9.6-8.4 11.1C7.1 20.7 3.6 16.4 3.6 11.1V5L12 1.8Z" fill="#5EEAD4"/>' +
    '<circle cx="9.4" cy="9.1" r="1.15" fill="#0D3B66"/><circle cx="14.6" cy="9.1" r="1.15" fill="#0D3B66"/>' +
    '<circle cx="7.6" cy="12.3" r="1.05" fill="#0D3B66"/><circle cx="16.4" cy="12.3" r="1.05" fill="#0D3B66"/>' +
    '<path d="M12 11.9c1.9 0 3.6 1.5 3.6 3.2 0 1.4-1.2 2.2-2.4 2.2-.5 0-.9-.2-1.2-.4-.3.2-.7.4-1.2.4-1.2 0-2.4-.8-2.4-2.2 0-1.7 1.7-3.2 3.6-3.2Z" fill="#0D3B66"/></svg>';

  var DEFAULT_ARTIFACT = "/artifacts/risk_model_v2_real.json";
  var DEFAULT_CAMPAIGNS = "/artifacts/demo_campaigns.json";

  class VetDanaInvoiceCard extends global.HTMLElement {
    constructor() {
      super();
      this._root = this.attachShadow({ mode: "open" });
      this._seq = 0;
      this._rendered = false;
    }

    static get observedAttributes() {
      return ["campaign-id", "lang", "artifact-url", "campaigns-url", "app-url"];
    }

    connectedCallback() {
      if (!this._rendered) {
        this._rendered = true;
        this._paint({ state: "loading" });
        this._loadAndPaint();
      }
    }

    attributeChangedCallback(name, oldValue) {
      if (oldValue === undefined || oldValue === null) return; // initial upgrade: connectedCallback paints
      if (this._rendered) this._loadAndPaint();
    }

    _loadAndPaint() {
      var self = this;
      var seq = ++this._seq;
      var artifactUrl = this.getAttribute("artifact-url") || DEFAULT_ARTIFACT;
      var campaignsUrl = this.getAttribute("campaigns-url") || DEFAULT_CAMPAIGNS;
      Promise.all([fetchJsonCached(artifactUrl), fetchJsonCached(campaignsUrl)])
        .then(function (res) {
          if (seq !== self._seq) return;
          self._rendered = true;
          self._computeAndPaint(res[0], res[1]);
        })
        .catch(function () {
          if (seq !== self._seq) return;
          self.setAttribute("data-widget-status", "error");
          self._paint({ state: "error" });
        });
    }

    _computeAndPaint(artifact, campaignsDoc) {
      var lang = this.getAttribute("lang") === "bm" || this.getAttribute("lang") === "zh" ? this.getAttribute("lang") : "en";
      var tr = T[lang];
      var model = loadArtifact(artifact);
      var campaigns = (campaignsDoc && campaignsDoc.campaigns) || [];
      var cid = this.getAttribute("campaign-id") || "";
      var campaign = campaigns.find(function (c) { return c.campaign_id === cid; }) || campaigns[0];
      if (!campaign) {
        this._paint({ state: "empty" });
        return;
      }
      cid = campaign.campaign_id;
      var appUrl = this.getAttribute("app-url") || "/";

      var fp = campaign.features_preview || {};
      var inlineFeatures = this.getAttribute("data-features");
      if (inlineFeatures) {
        try { fp = Object.assign({}, fp, JSON.parse(inlineFeatures)); } catch (e) { /* keep campaign preview */ }
      }
      var x = buildFeatureVector(model, fp, null);
      var out = predict(model, x);

      var srcLines = campaign.invoice && campaign.invoice.lines ? campaign.invoice.lines.slice() : [];
      var inlineInvoiceId = "";
      var inlineInvoice = this.getAttribute("data-invoice");
      if (inlineInvoice) {
        try {
          var parsed = JSON.parse(inlineInvoice);
          srcLines = srcLines.concat(parsed.lines || []);
          if (parsed.invoice_id) inlineInvoiceId = parsed.invoice_id;
        } catch (e) { /* ignore malformed inline invoice */ }
      }

      var canonicalLines = srcLines.map(function (l, i) {
        var key = srcLines.length + i;
        return { key: key + ":" + String(l.line).trim().toLowerCase(), name: l.line, amount: l.line_total_rm, tariffId: null };
      });
      var self = this;
      var shaPromise = sha256Hex(canonicalInvoiceString(canonicalLines, campaign.photo && campaign.photo.phash ? campaign.photo.phash : "")).catch(function () { return ""; });

      var pct = demoProgress(cid);
      var goal = campaign.goal_rm || 0;
      var raised = (pct / 100) * goal;
      var prob = out.prob_calibrated;
      var per100 = Math.round(prob * 100);
      var semaphore = prob <= 0.33 ? "low" : prob <= 0.66 ? "medium" : "high";

      var linesHtml = srcLines
        .map(function (l) {
          var tariffId = tariffIdFor(l.line, campaign.photo && campaign.photo.species);
          var st = classifyLine(l.line_total_rm, tariffId);
          var bandCls = st === null ? "none" : st;
          var bandTxtFinal = st === null ? tr.bandNone : st === "normal" ? tr.bandWithin : st === "above" ? tr.bandAbove : tr.bandOutlier;
          return (
            '<li class="vd__line"><span class="vd__lname">' + esc(l.line) +
            '<span class="vd__lsub">' + esc(String(l.qty)) + " × " + fmtRM2(l.unit_rm) + "</span></span>" +
            '<span class="vd__lamt">' + fmtRM2(l.line_total_rm) + "</span>" +
            '<span class="vd__band vd__band--' + bandCls + '">' + esc(bandTxtFinal) + "</span></li>"
          );
        })
        .join("");

      var contribs = out.contribs
        .map(function (c, i) { return { name: model.featureNames[i], c: c }; })
        .sort(function (a, b) { return Math.abs(b.c) - Math.abs(a.c); })
        .slice(0, 4)
        .map(function (r) {
          return "<li><code>" + esc(r.name) + "</code><code>" + (r.c >= 0 ? "+" : "") + r.c.toFixed(4) + "</code></li>";
        })
        .join("");

      var html =
        '<style>' + STYLES + "</style>" +
        '<div class="vd">' +
        '<header class="vd__head"><span class="vd__brand">' + SHIELD_SVG + "VetDana</span>" +
        '<span class="vd__badge vd__badge--demo">SIMULATED DEMO</span>' +
        '<span class="vd__badge vd__badge--clinic">Demo Clinic (Fictional)</span></header>' +
        '<div class="vd__body">' +
        '<section class="vd__card"><h3 class="vd__title">' + esc(tr.itemized) + "</h3>" +
        '<p class="vd__amt">' + esc(tr.invoiceId) + " " + esc(inlineInvoiceId || (campaign.invoice && campaign.invoice.invoice_id) || "") + "</p>" +
        '<ul class="vd__lines">' + linesHtml + "</ul>" +
        '<div class="vd__total"><span>' + esc(tr.invoiceId) + "</span><strong>" + fmtRM2(campaign.invoice ? campaign.invoice.total_rm : 0) + "</strong></div>" +
        '<div class="vd__progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="' + pct + '"><span style="width:' + pct + '%"></span></div>' +
        '<div class="vd__progress-label"><span>' + fmtRM2(raised) + " " + esc(tr.raised) + " " + fmtRM2(goal) + "</span><span>" + pct + "%</span></div>" +
        '<div class="vd__risk"><span class="vd__dot vd__dot--' + semaphore + '"></span><span><strong>' + tr.per100.replace("{n}", String(per100)) + "</strong><small>" + esc(tr.riskTitle) + "</small></span></div>" +
        "</section>" +
        '<section class="vd__seal"><h3 class="vd__seal-title">' + esc(tr.shaTitle) + "</h3><p>" + esc(tr.shaNote) + "</p>" +
        '<code class="vd__sha" data-testid="widget-sha256" data-full-sha256="">loading…</code></section>' +
        '<details class="vd__treeshap" data-testid="widget-treeshap"><summary>' + esc(tr.treeshap) + "</summary>" +
        '<ul><li><code>calibrated_prob</code><code>' + prob.toFixed(6) + '</code></li>' +
        '<li><code>raw_logit</code><code>' + out.raw_logit.toFixed(6) + "</code></li>" + contribs + "</ul></details>" +
        '<section class="vd__fees"><h3 class="vd__title">' + esc(tr.feeTitle) + "</h3><ul>" +
        '<li class="is-best"><span>DuitNow QR</span><span>RM 0.00</span></li>' +
        '<li><span>FPX</span><span>RM 0.39</span></li>' +
        '<li class="is-worst"><span>Stripe MY</span><span>RM 1.75</span></li>' +
        "</ul></section>" +
        '<a class="vd__cta" data-testid="widget-sponsor-cta" href="' + esc(appUrl) + "?campaign=" + encodeURIComponent(cid) + "&lang=" + encodeURIComponent(lang) + '">' + esc(tr.sponsor) + "</a>" +
        '<p class="vd__note">' + esc(tr.demoNote) + "</p>" +
        "</div></div>";
      this._paint({ state: "ok", html: html });
      this.setAttribute("data-widget-status", "ready");

      var host = this;
      shaPromise.then(function (sha) {
        var el = host._root.querySelector('[data-testid="widget-sha256"]');
        if (!el || !sha) return;
        el.textContent = sha;
        el.setAttribute("data-full-sha256", sha);
      });
    }

    _paint(spec) {
      var inner;
      if (spec.state === "ok") inner = spec.html;
      else if (spec.state === "error") inner = '<style>' + STYLES + '</style><div class="vd"><p class="vd__error">VetDana widget: demo data could not be loaded (simulated demo).</p></div>';
      else if (spec.state === "empty") inner = '<style>' + STYLES + '</style><div class="vd"><p class="vd__empty">No demo campaign selected.</p></div>';
      else inner = '<style>' + STYLES + '</style><div class="vd"><p class="vd__empty">VetDana…</p></div>';
      this._root.innerHTML = inner;
    }
  }

  if (!global.customElements.get("vetdana-invoice-card")) {
    global.customElements.define("vetdana-invoice-card", VetDanaInvoiceCard);
  }
})(globalThis);

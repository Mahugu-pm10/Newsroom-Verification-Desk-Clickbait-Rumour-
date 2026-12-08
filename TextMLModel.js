// TextMLModel.js - STEP 2: genuine machine learning written from scratch (no libraries, no cloud APIs).
// Trains in the browser at page load from CASE.training (labelled example texts in CaseKnowledge.js).
const LABELS = Object.keys(CASE.training);
const DOCS = LABELS.flatMap(l => CASE.training[l].map(t => [NLP.analyse(t).tokens, l, t]));   // [tokens, label, text]
const VOCAB = [...new Set(DOCS.flatMap(d => d[0]))];
const softmax = o => { const m = Math.max(...Object.values(o)), e = {}; let z = 0; for (const k in o) { e[k] = Math.exp(o[k] - m); z += e[k]; } for (const k in e) e[k] /= z; return e; };
const cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / (Math.sqrt(x * y) || 1); };
const IDF = {}; VOCAB.forEach(w => IDF[w] = Math.log((1 + DOCS.length) / (1 + DOCS.filter(d => d[0].includes(w)).length)) + 1);
const vec = toks => VOCAB.map(w => toks.filter(t => t === w).length * IDF[w]);   // TF-IDF vector

// Logistic Regression (binary): labels[0] = negative class, labels[1] = positive class. Trained by gradient descent.
// Inputs = bag-of-words + optional hand-made numeric features from CASE.numeric(text, analysis).
const ML = (() => {
  const ex = t => { const a = NLP.analyse(t); return VOCAB.map(w => Math.min(a.tokens.filter(x => x === w).length, 2) / 2).concat(CASE.numeric ? CASE.numeric(t, a) : []); };
  const X = DOCS.map(d => [ex(d[2]), d[1] === LABELS[1] ? 1 : 0]), w = Array(X[0][0].length).fill(0); let b = 0;
  const p = x => 1 / (1 + Math.exp(-(b + x.reduce((s, v, i) => s + v * w[i], 0))));
  for (let e = 0; e < 400; e++) X.forEach(([x, y]) => { const g = p(x) - y; for (let i = 0; i < w.length; i++) w[i] -= .3 * g * x[i]; b -= .3 * g; });
  return { name: 'Logistic Regression', classify(t) { const q = p(ex(t)); return { [LABELS[0]]: 1 - q, [LABELS[1]]: q }; } };
})();

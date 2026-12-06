(function (root) {
  'use strict';
  function predict(D, x) {
    var z = D.classes.map(function (_, c) {
      var s = D.intercept[c];
      for (var j = 0; j < 4; j++) s += ((x[j] - D.mean[j]) / D.scale[j]) * D.coef[c][j];
      return s;
    });
    var m = Math.max.apply(null, z), e = z.map(function (v) { return Math.exp(v - m); }), t = e.reduce(function (a, b) { return a + b; }, 0);
    return e.map(function (v) { return v / t; });
  }
  root.IrisDemo = { predict: predict };
  if (typeof document === 'undefined') return;
  var D = root.DEMO, $ = function (id) { return document.getElementById(id); }, form = $('f'), sliders = [];
  D.features.forEach(function (name, j) {
    var wrap = document.createElement('div'), l = document.createElement('label'), o = document.createElement('output'), r = document.createElement('input');
    wrap.className = 'field'; r.type = 'range'; r.id = 'f' + j; l.htmlFor = r.id;
    r.min = D.ranges[j][0]; r.max = D.ranges[j][1]; r.step = 0.1; r.value = ((D.ranges[j][0] + D.ranges[j][1]) / 2).toFixed(1);
    l.textContent = name.replace(' (cm)', '') + ' '; l.appendChild(o); l.appendChild(document.createTextNode(' cm'));
    r.addEventListener('input', update); wrap.appendChild(l); wrap.appendChild(r); form.appendChild(wrap); sliders.push([r, o]);
  });
  function update() {
    var x = sliders.map(function (s) { var v = Number(s[0].value); s[1].textContent = v.toFixed(1); return v; });
    var p = predict(D, x), best = p.indexOf(Math.max.apply(null, p));
    $('species').textContent = 'Iris ' + D.classes[best];
    var box = $('probs'); box.textContent = '';
    p.forEach(function (v, i) {
      var row = document.createElement('div'), n = document.createElement('span'), bar = document.createElement('div'), f = document.createElement('i'), pct = document.createElement('span');
      row.className = 'prob' + (i === best ? ' top' : ''); n.textContent = D.classes[i]; f.style.width = (v * 100).toFixed(1) + '%'; pct.textContent = Math.round(v * 100) + '%';
      bar.appendChild(f); row.appendChild(n); row.appendChild(bar); row.appendChild(pct); box.appendChild(row);
    });
  }
  $('acc').textContent = 'Accuracy on the held-out test set: ' + (D.test_accuracy * 100).toFixed(1) + '%.';
  $('rnd').addEventListener('click', function () {
    var s = D.samples[Math.floor(Math.random() * D.samples.length)];
    sliders.forEach(function (sl, j) { sl[0].value = s[j]; }); update();
  });
  update();
})(typeof window !== 'undefined' ? window : globalThis);

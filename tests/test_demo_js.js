// Checks the static browser demo against the Python model (run: node tests/test_demo_js.js)
const fs = require('fs'), vm = require('vm');
const ctx = {}; ctx.window = ctx; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(__dirname + '/../docs/data.js', 'utf8'), ctx);
vm.runInContext(fs.readFileSync(__dirname + '/../docs/app.js', 'utf8'), ctx);
let fails = 0; function check(n, c) { console.log((c ? 'ok - ' : 'FAIL - ') + n); if (!c) fails++; }
const p = ctx.IrisDemo.predict(ctx.DEMO, [5.9, 3.0, 5.1, 1.8]);
check('matches the Python pipeline probabilities', Math.abs(p[2] - 0.68216084) < 0.001 && Math.abs(p[1] - 0.3138675) < 0.001);
check('probabilities sum to 1', Math.abs(p.reduce((a, b) => a + b) - 1) < 1e-9);
process.exit(fails ? 1 : 0);

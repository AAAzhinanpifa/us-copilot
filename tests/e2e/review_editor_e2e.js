// 审查主界面的真实浏览器端到端验证（需要本机 Chrome + playwright-core）。
// 先起 tests/e2e/review_editor_server.py，再把它的 stdout 日志文件路径作为第一个参数传入；
// playwright-core 的位置用环境变量 PLAYWRIGHT_CORE 指定（默认尝试直接 require）。
// 覆盖：打开即有成型标注、拖顶点微调保存、抛弃机器标注重标、无病灶删除、
// 原样可用不写沙箱、撤销回到机器原样、删光=无病灶、分组筛选、显示模式切换、患者目录零改动。
// 真实 Chrome 端到端验证：主界面直接显示成型标注，三条路径可走通。
let chromium;
try { ({ chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core')); }
catch (e) { console.error('找不到 playwright-core，请用环境变量 PLAYWRIGHT_CORE 指定其目录'); process.exit(3); }
const fs = require('fs');
const crypto = require('crypto');

const info = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const results = [];
function check(name, ok, detail) {
  results.push({ name, ok: !!ok, detail });
  console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  ' + detail : ''));
}
function hashTree(dir) {
  const out = {};
  for (const pid of fs.readdirSync(dir)) {
    const d = dir + '/' + pid;
    for (const f of fs.readdirSync(d)) out[pid + '/' + f] = crypto.createHash('md5').update(fs.readFileSync(d + '/' + f)).digest('hex');
  }
  return JSON.stringify(out);
}
const G = (page, expr) => page.evaluate(expr);

(async () => {
  const before = hashTree(info.reports);
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  const dialogs = [];
  page.on('dialog', async d => { dialogs.push(d.message()); await d.dismiss(); });
  page.on('pageerror', e => check('无 JS 报错', false, e.message));
  await page.goto(info.url);

  // 1. 打开即有成型标注
  await page.waitForFunction(() => document.getElementById('edittip').textContent.includes('个轮廓'), null, { timeout: 10000 });
  let s = await G(page, '({idx, n: polys.length, m: machine.length, dirty, p0: polys[0] && polys[0].points[0]})');
  check('打开即显示机器成型标注（1 个轮廓）', s.idx === 0 && s.n === 1 && s.m === 1 && s.dirty === false, JSON.stringify(s));
  check('无需进入编辑模式：editbar/editMode 已移除', await G(page, "!document.getElementById('editbar') && typeof editMode === 'undefined'"));
  check('画布可见且有尺寸', await G(page, '(() => { const c = document.getElementById("cvs"); const r = c.getBoundingClientRect(); return r.width > 100 && r.height > 100; })()'));
  await page.screenshot({ path: '/tmp/rg_e2e_1.png' });

  // canvas 坐标换算
  const cvPt = async (x, y) => G(page, `(() => { const c = document.getElementById("cvs"), r = c.getBoundingClientRect();
      return [r.left + ${x} * r.width / natW, r.top + ${y} * r.height / natH]; })()`);

  // 1b. 一图多框：画布画橙色编号框，数字键 2 取消/恢复框 2
  s = await G(page, '({nb: boxes.length, tip: document.getElementById("edittip").textContent})');
  check('多框图画布带 2 个编号候选框', s.nb === 2, JSON.stringify(s));
  await page.keyboard.press('2');
  await page.waitForFunction(() => ready && rejected[items[0].id] && rejected[items[0].id].includes(1) && boxes.length === 1, null, { timeout: 10000 });
  s = await G(page, '({nb: boxes.length, rej: rejected[items[0].id]})');
  check('按 2 取消框2后只剩 1 个框', s.nb === 1 && s.rej[0] === 1, JSON.stringify(s));
  await page.keyboard.press('2');
  await page.waitForFunction(() => ready && !(rejected[items[0].id] || []).length && boxes.length === 2, null, { timeout: 10000 });
  s = await G(page, '({nb: boxes.length})');
  check('再按 2 恢复框2', s.nb === 2, JSON.stringify(s));

  // 2. 微调：拖离 (300,80) 最近的顶点 → (+40,+30)
  const vi = await G(page, '(() => { let bi = 0, bd = 1e9; polys[0].points.forEach((p, i) => { const d = Math.hypot(p[0] - 300, p[1] - 80); if (d < bd) { bd = d; bi = i; } }); return bi; })()');
  check('机器轮廓含顶点 (300,80)（嵌套修正后为 4 顶点矩形）', await G(page, `polys[0].points.length`) === 4);
  // 先点轮廓内部选中，再开控制点（handleMode），再拖顶点
  let [cx0, cy0] = await cvPt(200, 170);   // 矩形内部
  await page.mouse.click(cx0, cy0);
  await page.waitForFunction(() => sel >= 0 && handleMode, null, { timeout: 5000 });
  // 选中后 handleMode 已为 true，不需要再按 E
  let [x, y] = await cvPt(300, 80);
  await page.mouse.move(x, y); await page.mouse.down();
  await page.mouse.move(x + 20, y + 10, { steps: 3 }); await page.mouse.move(x + 40, y + 30, { steps: 5 }); await page.mouse.up();
  s = await G(page, `({p: polys[0].points[${vi}], dirty})`);
  check('拖动顶点后坐标改变且标记未保存', Math.abs(s.p[0] - 340) < 3 && Math.abs(s.p[1] - 110) < 3 && s.dirty, JSON.stringify(s));

  // 未保存时按 ← 应弹确认；取消则停留
  await page.keyboard.press('ArrowLeft');
  check('有未保存改动时翻页前弹确认', dialogs.length === 1 && (await G(page, 'idx')) === 0, dialogs.join('|'));

  // 保存
  await page.keyboard.press('Enter');
  await page.waitForFunction(() => ready && idx === 1, null, { timeout: 10000 });
  const v1 = JSON.parse(fs.readFileSync(info.verdicts, 'utf8'));
  const sb1 = info.sandbox + '/P101/20250106150000001.json';
  const sb1doc = JSON.parse(fs.readFileSync(sb1, 'utf8'));
  check('Enter 保存为 edited 并跳到下一张', v1[info.ids[0]].verdict === 'edited', v1[info.ids[0]].verdict);
  check('沙箱 JSON 写入微调后的顶点', sb1doc.shapes.length === 1 && Math.abs(sb1doc.shapes[0].points[vi][0] - 340) < 3 && Math.abs(sb1doc.shapes[0].points[vi][1] - 110) < 3, JSON.stringify(sb1doc.shapes[0].points));
  check('沙箱 imageWidth/Height 正确', sb1doc.imageWidth === 640 && sb1doc.imageHeight === 480);

  // 3. 抛弃机器标注重标（图 b）
  s = await G(page, '({idx, n: polys.length})');
  check('第二张载入机器标注', s.idx === 1 && s.n === 1, JSON.stringify(s));
  await page.keyboard.press('r');
  s = await G(page, '({n: polys.length, drawMode, dirty, tip: document.getElementById("edittip").textContent})');
  check('R 清空机器标注并进入描点', s.n === 0 && s.drawMode && s.dirty, s.tip);
  const quad = [[150, 120], [420, 140], [400, 330], [170, 300]];
  for (const [qx, qy] of quad.slice(0, 3)) { const [px, py] = await cvPt(qx, qy); await page.mouse.click(px, py); }
  s = await G(page, '({n: curPoly.points.length})');
  check('点击 3 次记 3 个顶点', s.n === 3, JSON.stringify(s));
  let [lx, ly] = await cvPt(quad[3][0], quad[3][1]);
  await page.mouse.dblclick(lx, ly);   // 第 4 个顶点 = 双击的第一下，第二下闭合
  s = await G(page, '({n: polys.length, pts: polys[0] && polys[0].points.length, drawMode})');
  check('双击闭合为多边形（无重复顶点）', s.n === 1 && s.pts === 4 && !s.drawMode, JSON.stringify(s));
  await page.screenshot({ path: '/tmp/rg_e2e_2.png' });
  await page.keyboard.press('Enter');
  await page.waitForFunction(() => ready && idx === 2, null, { timeout: 10000 });
  const v2 = JSON.parse(fs.readFileSync(info.verdicts, 'utf8'));
  const sb2 = JSON.parse(fs.readFileSync(info.sandbox + '/P101/20250106150000002.json', 'utf8'));
  check('重标保存为 edited', v2[info.ids[1]].verdict === 'edited', v2[info.ids[1]].verdict);
  const got = sb2.shapes[0].points.map(p => p.map(Math.round));
  check('沙箱里是人工描的新轮廓', sb2.shapes.length === 1 && sb2.shapes[0].points.length === 4 && got.every((p, i) => Math.abs(p[0] - quad[i][0]) < 4 && Math.abs(p[1] - quad[i][1]) < 4), JSON.stringify(got));

  // 4. 第三张（无 JSON，机器 0 轮廓）按 S → unsure
  await page.waitForFunction(() => ready && idx === 2, null, { timeout: 10000 });
  await page.keyboard.press('s');
  await page.waitForFunction(() => document.getElementById('done').style.display === 'block', null, { timeout: 10000 });
  await page.waitForTimeout(400);   // 等 POST 落盘
  const v3 = JSON.parse(fs.readFileSync(info.verdicts, 'utf8'));
  check('无标注的图按 S 记 unsure', v3[info.ids[2]].verdict === 'unsure' && !fs.existsSync(info.sandbox + '/P102/20250106150000003.json'));

  // 5. 返工：← 回图 b，N → no_lesion
  await page.keyboard.press('ArrowLeft');            // 结束页 → 图 c
  await page.waitForFunction(() => ready && idx === 2, null, { timeout: 10000 });
  await page.keyboard.press('ArrowLeft');            // → 图 b
  await page.waitForFunction(() => ready && idx === 1, null, { timeout: 10000 });
  s = await G(page, '({idx, n: polys.length, edited: baseEdited, tip: document.getElementById("edittip").textContent})');
  check('返工回到图 b，载入人工版', s.idx === 1 && s.n === 1 && s.edited, s.tip);
  await page.keyboard.press('n');
  await page.waitForFunction(() => ready && idx === 2 && verdicts[items[1].id] === 'no_lesion', null, { timeout: 10000 });
  check('返工模式保存后自动走到下一张（图 c）', true);
  await page.waitForTimeout(400);   // 等 POST 落盘
  const v4 = JSON.parse(fs.readFileSync(info.verdicts, 'utf8'));
  const sb2b = JSON.parse(fs.readFileSync(info.sandbox + '/P101/20250106150000002.json', 'utf8'));
  check('N 记为 no_lesion 且轮廓清空', v4[info.ids[1]].verdict === 'no_lesion' && sb2b.shapes.length === 0, JSON.stringify([v4[info.ids[1]], sb2b.shapes.length]));

  // 6. ← 回图 b，U → 判定清除 + 沙箱删除 → 回到机器原样
  await page.keyboard.press('ArrowLeft');
  await page.waitForFunction(() => ready && idx === 1, null, { timeout: 10000 });
  await page.keyboard.press('u');
  await page.waitForFunction(() => idx === 1 && !verdicts[items[1].id] && ready, null, { timeout: 10000 });
  await page.waitForTimeout(200);
  s = await G(page, '({idx, n: polys.length, edited: baseEdited})');
  check('U 撤销后回到机器原样', s.idx === 1 && s.n === 1 && !s.edited && !fs.existsSync(info.sandbox + '/P101/20250106150000002.json'));

  // 6b. 机器标注原样按 A → usable，不写沙箱；保存后走到图 c，再 ← 回图 b
  await page.keyboard.press('a');
  await page.waitForFunction(() => ready && idx === 2 && verdicts[items[1].id] === 'usable', null, { timeout: 10000 });
  await page.waitForTimeout(400);   // 等 POST 落盘
  const v4b = JSON.parse(fs.readFileSync(info.verdicts, 'utf8'));
  check('无改动按 A 记 usable 且不写沙箱', v4b[info.ids[1]].verdict === 'usable' && !fs.existsSync(info.sandbox + '/P101/20250106150000002.json'));

  // 7. 删除轮廓（Del）后 Enter → no_lesion（全删=无病灶）
  await page.keyboard.press('ArrowLeft');
  await page.waitForFunction(() => ready && idx === 1, null, { timeout: 10000 });
  await page.keyboard.press('Delete');
  s = await G(page, '({n: polys.length, dirty, tip: document.getElementById("edittip").textContent})');
  check('Del 删除轮廓', s.n === 0 && s.dirty, s.tip);
  await page.keyboard.press('Enter');
  await page.waitForFunction(() => ready && idx === 2 && verdicts[items[1].id] === 'no_lesion', null, { timeout: 10000 });
  await page.waitForTimeout(400);   // 等 POST 落盘
  const v5 = JSON.parse(fs.readFileSync(info.verdicts, 'utf8'));
  check('删光后 Enter 记为 no_lesion', v5[info.ids[1]].verdict === 'no_lesion');

  // 8. 分组筛选
  await page.selectOption('#groupfilter', 'twin');
  check('筛选「有孪生」', (await G(page, 'document.getElementById("groupinfo").textContent')) === '当前范围 0 张');
  await page.selectOption('#groupfilter', 'untwin');
  check('筛选「无孪生」', (await G(page, 'document.getElementById("groupinfo").textContent')) === '当前范围 3 张');
  await page.selectOption('#groupfilter', 'all');

  // 9. 显示模式切换后画布仍有尺寸
  await page.selectOption('#mode', 'overlay');
  await page.selectOption('#mode', 'raw');
  await page.selectOption('#mode', 'split');
  await page.waitForTimeout(200);
  check('切换显示模式后画布仍可绘制', await G(page, '(() => { const c = document.getElementById("cvs"); return c.width > 100 && c.height > 100; })()'));
  await page.screenshot({ path: '/tmp/rg_e2e_3.png' });

  // 11. 全部已判时重新打开：直接进返工模式显示第一张，而不是停在结束页
  await page.reload();
  await page.waitForFunction(() => ready && idx === 0 && revisit, null, { timeout: 10000 });
  check('全部已判后重开：直接进返工模式显示第一张', await G(page, 'document.getElementById("done").style.display === "none" && document.getElementById("finishbtn").style.display !== "none"'));

  // 12. → 下一张；判定筛选
  await page.keyboard.press('ArrowRight');
  await page.waitForFunction(() => ready && idx === 1, null, { timeout: 10000 });
  check('→ 翻到下一张', true);
  await page.selectOption('#vfilter', 'unusable');
  await page.waitForFunction(() => vfilter === 'unusable' && document.getElementById('groupinfo').textContent.includes('0 张'), null, { timeout: 10000 });
  check('筛选「不可用」：本批没有 → 提示范围 0 张', (await G(page, 'document.getElementById("msg").textContent')).includes('没有图'));
  await page.selectOption('#vfilter', 'no_lesion');
  await page.waitForFunction(() => ready && idx === 1 && polys.length === 0, null, { timeout: 10000 });
  check('筛选「无病灶」：跳到图 b（空轮廓）', (await G(page, 'document.getElementById("groupinfo").textContent')) === '当前范围 1 张');
  // 筛选态下保存后走到范围内下一张（没有则停在当前张）
  await page.keyboard.press('r');
  for (const [qx, qy] of [[200, 200], [300, 220], [260, 320]]) { const [px, py] = await cvPt(qx, qy); await page.mouse.click(px, py); }
  await page.keyboard.press('Enter');                  // 闭合
  await page.keyboard.press('Enter');                  // 保存
  await page.waitForFunction(() => ready && verdicts[items[1].id] === 'edited', null, { timeout: 10000 });
  await page.waitForTimeout(400);
  check('筛选态下重标保存为 edited', JSON.parse(fs.readFileSync(info.verdicts, 'utf8'))[info.ids[1]].verdict === 'edited');
  await page.selectOption('#vfilter', 'all');
  await page.waitForFunction(() => vfilter === 'all' && ready, null, { timeout: 10000 });

  // 10. 患者目录零改动
  check('患者目录（合成）未被修改', hashTree(info.reports) === before);

  await browser.close();
  const failed = results.filter(r => !r.ok);
  console.log(`\n${results.length - failed.length}/${results.length} 通过`);
  process.exit(failed.length ? 1 : 0);
})().catch(e => { console.error('E2E 崩溃:', e); process.exit(2); });

"""只绑定 127.0.0.1 的人工选图/ROI/四点组复核页面，不上传影像。

用法：python scripts/ref_review.py P001 P004 --port 8765
此适配器只负责本机交互，业务操作委派 core.reference。
"""
import argparse
import json
import secrets
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import patients, reference  # noqa: E402

PAGE = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>医生提示图 · 本地复核</title><style>
*{box-sizing:border-box}body{margin:0;background:#f6f8fa;color:#182735;font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}header{padding:18px 24px;background:#fff;border-bottom:1px solid #dce4ec}h1{font-size:21px;margin:0}small,.muted{color:#526778}main{display:grid;grid-template-columns:230px 1fr 320px;gap:16px;padding:20px}section,aside{background:white;border:1px solid #dce4ec;border-radius:12px;padding:16px;min-width:0}button,select,input,textarea{font:inherit;border:1px solid #bacbd9;border-radius:6px;padding:8px;background:white;color:#182735}button{cursor:pointer}button.primary{background:#175faa;color:white;border-color:#175faa}button:disabled{opacity:.5;cursor:default}label{display:block;margin:12px 0}label input[type=checkbox]{margin-right:8px}input[type=text],input[type=number],textarea{width:100%}.list{max-height:65vh;overflow:auto}.item{width:100%;text-align:left;margin:5px 0;font-size:12px;overflow-wrap:anywhere}.item.active{border-color:#175faa;background:#eaf4ff}canvas{max-width:100%;height:auto;border:1px solid #dce4ec;touch-action:none;cursor:crosshair}.status{padding:10px;border-radius:6px;background:#eef4f8;white-space:pre-wrap;overflow-wrap:anywhere;margin-top:12px}.bar{display:flex;gap:8px;flex-wrap:wrap}.warn{color:#9a4d13;background:#fff4e7;padding:10px;border-radius:6px}.bad{background:#fff0ed;color:#923924}.ok{background:#e9f7ef;color:#1a6044}h2{font-size:16px;margin:0 0 10px}@media(max-width:1000px){main{grid-template-columns:180px 1fr}aside{grid-column:1/-1}}@media(max-width:650px){main{display:block}section,aside{margin-bottom:12px}}
</style></head><body><header><h1>医生提示图 · 本地复核</h1><small>PDF 候选 → 人工选图 → 确认有效区域 → 检测 → 每组四点复核。仅本机，不上传；候选框不是独立真值。</small></header><main><section><h2>1 · 图片候选</h2><select id="pid"></select><p><button id="extract">提取 PDF 全部嵌入图</button></p><small>现有 ref 不覆盖；logo 或无提示图请选择“跳过”。页面组合图请另查原 PDF。</small><div class="list" id="list"></div></section><section><h2 id="title">请选择图片</h2><div class="bar"><button id="suggest">恢复机器区域建议</button><button id="add">切换补点模式</button><button id="undo">撤销最后补点</button></div><p class="muted">拖动框出完整超声图像区域，排除上方信息栏及侧边黑色界面；不要只框病灶。蓝框＝ROI，红点＝检测候选，橙点＝人工补点。</p><canvas id="canvas" width="640" height="400"></canvas><div class="status" id="msg">先从左侧选择图片。</div></section><aside><h2>2 · 选择与区域确认</h2><label><input type="checkbox" id="selected">这张图带医生测量提示，选作参照</label><label>有效区域 [x1,y1,x2,y2]<input type="text" id="roi" placeholder="拖动蓝框或输入原图坐标"></label><label><input type="checkbox" id="roiok">我已检查 ROI：不含界面文字，未裁掉十字</label><div class="bar"><button class="primary" id="detect">仅在确认区域内检测</button><button id="pending">保存选图与区域（待完成）</button></div><h2 style="margin-top:20px">3 · 每测量组四个十字</h2><label>本图实际测量组总数<input type="number" id="expected" min="1" value="1"></label><label>分组编号（页面编号从 1 开始）<textarea id="groups" rows="3" placeholder="1,2,3,4;5,6,7,8"></textarea></label><label>明确排除的误检点编号<input type="text" id="rejected" placeholder="例如 9,10；没有则留空"></label><small>多组用分号分隔；每组四点。所有候选都须分组或明确排除；漏点可在图上人工补点，绝不自动凑四个。</small><label><input type="checkbox" id="boxok">我已核对点位、完整组数及分组，确认这些候选框</label><div class="bar"><button class="primary" id="save">保存确认</button><button id="skip">跳过此图</button></div><p class="warn">自动区域确认尚未开放。人工纠正后的点用于工作流，不冒充独立盲标真值。</p><small id="path"></small></aside></main><script>
const token=new URLSearchParams(location.search).get('token'),$=id=>document.getElementById(id);let entries=[],cur=null,img=new Image(),roi=null,points=[],machineN=0,adding=false,start=null,detectSHA=null;
const api=async(route,body)=>{const r=await fetch(route+'?token='+encodeURIComponent(token),{method:body?'POST':'GET',headers:body?{'Content-Type':'application/json','X-Review-Token':token}:{},body:body?JSON.stringify(body):undefined});const data=await r.json();if(!r.ok)throw Error(data.error||'请求失败');return data};
function message(text,kind=''){ $('msg').textContent=text;$('msg').className='status '+kind;}
async function run(fn){try{await fn()}catch(e){message(e.message,'bad')}}
function roiText(){ $('roi').value=roi?roi.join(','):'';}
function clearDetection(){points=[];machineN=0;detectSHA=null;$('groups').value='';$('rejected').value='';$('boxok').checked=false;}
function draw(){const c=$('canvas'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);if(!cur)return;x.drawImage(img,0,0);const unit=Math.max(1,c.width/640);x.lineWidth=2*unit;if(roi){x.strokeStyle='#185fa5';x.strokeRect(roi[0],roi[1],roi[2]-roi[0],roi[3]-roi[1]);}points.forEach((p,i)=>{x.strokeStyle=i<machineN?'#bd3131':'#b86700';x.beginPath();x.arc(p[0],p[1],9*unit,0,2*Math.PI);x.stroke();x.fillStyle=x.strokeStyle;x.font=(15*unit)+'px sans-serif';x.fillText(i+1,p[0]+11*unit,p[1]-5*unit)});try{parseGroups().forEach(g=>{if(g.length!==4)return;const ps=g.map(i=>points[i]);if(ps.some(p=>!p))return;const xs=ps.map(p=>p[0]),ys=ps.map(p=>p[1]);x.strokeStyle='#21824c';x.strokeRect(Math.min(...xs),Math.min(...ys),Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys));})}catch{}}
function list(){ $('list').replaceChildren();entries.forEach(e=>{const b=document.createElement('button');b.className='item'+(cur&&cur.image===e.image?' active':'');b.textContent=e.image+' · '+(e.review.stale?'旧确认失效':e.review.boxes_confirmed?'已确认 '+e.review.groups.length+'组':e.review.selected===false?'已跳过':e.review.selected?'已选，待完成':'待选择');b.onclick=()=>choose(e);$('list').appendChild(b)})}
function choose(e){cur=e;clearDetection();roi=e.review.roi||e.suggestion.roi;adding=false;$('add').textContent='切换补点模式';$('roiok').checked=e.review.roi_confirmed===true;$('selected').checked=e.review.selected===true;$('expected').value=e.review.expected_groups||1;$('title').textContent=e.image+' · '+e.width+'×'+e.height;roiText();if(e.review.boxes_confirmed){points=e.review.centers;machineN=e.review.point_source==='machine'?points.length:0;detectSHA=e.sha256;$('groups').value=e.review.groups.map(g=>g.indices.map(i=>i+1).join(',')).join(';');$('rejected').value=e.review.rejected_indices.map(i=>i+1).join(',');$('boxok').checked=true;}img.onload=()=>{$('canvas').width=img.naturalWidth;$('canvas').height=img.naturalHeight;draw()};img.src='/image?token='+encodeURIComponent(token)+'&pid='+encodeURIComponent($('pid').value)+'&image='+encodeURIComponent(e.image);message(e.review.stale?'图像变化，旧确认已失效，请重新复核。':e.suggestion.note);list();}
const get=async(route,params={})=>{const q=new URLSearchParams({...params,token});const r=await fetch(route+'?'+q);const d=await r.json();if(!r.ok)throw Error(d.error||'请求失败');return d};
const reload=async()=>{entries=(await get('/api/list',{pid:$('pid').value})).images;cur=null;list();if(entries.length)choose(entries[0]);else{draw();message('尚无候选，点击“提取 PDF 全部嵌入图”。')}};
function cursor(e){const r=$('canvas').getBoundingClientRect();return [Math.round((e.clientX-r.left)*$('canvas').width/r.width),Math.round((e.clientY-r.top)*$('canvas').height/r.height)]}
$('canvas').onpointerdown=e=>{if(!cur)return;const p=cursor(e);if(adding){if(!$('selected').checked||!$('roiok').checked||!roi||!detectSHA){message('先选图、确认 ROI 并运行检测，再人工补漏点。','bad');return}if(p[0]<roi[0]||p[0]>=roi[2]||p[1]<roi[1]||p[1]>=roi[3])return;points.push(p);$('boxok').checked=false;draw();return}start=p;$('canvas').setPointerCapture(e.pointerId)};
$('canvas').onpointerup=e=>{if(!start)return;const p=cursor(e);roi=[Math.max(0,Math.min(start[0],p[0])),Math.max(0,Math.min(start[1],p[1])),Math.min(img.width,Math.max(start[0],p[0])),Math.min(img.height,Math.max(start[1],p[1]))];start=null;roiText();$('roiok').checked=false;clearDetection();draw()};
$('roi').onchange=()=>{roi=$('roi').value.split(',').map(Number);$('roiok').checked=false;clearDetection();draw()};$('suggest').onclick=()=>{if(!cur)return;roi=cur.suggestion.roi;roiText();$('roiok').checked=false;clearDetection();draw()};$('selected').onchange=()=>{clearDetection();draw()};$('roiok').onchange=()=>{clearDetection();draw()};$('groups').oninput=()=>{$('boxok').checked=false;draw()};$('rejected').oninput=()=>{$('boxok').checked=false};$('expected').oninput=()=>{$('boxok').checked=false};
$('add').onclick=()=>{adding=!adding;$('add').textContent=adding?'补点模式开启：点击漏检中心':'切换补点模式'};$('undo').onclick=()=>{if(points.length>machineN){points.pop();$('boxok').checked=false;draw()}};
function base(){if(!cur)throw Error('请先选择图片');return {pid:$('pid').value,image:cur.image,selected:$('selected').checked,roi,roi_confirmed:$('roiok').checked,sha256:cur.sha256}};
function parseIds(s){if(!s.trim())return [];return s.split(/[,，\s]+/).filter(Boolean).map(v=>{if(!/^\d+$/.test(v)||Number(v)<1)throw Error('编号必须是正整数');return Number(v)-1})}
function parseGroups(){return $('groups').value.split(/[;；\n]+/).filter(s=>s.trim()).map(parseIds)}
$('detect').onclick=()=>run(async()=>{const b=base();$('detect').disabled=true;message('正在确认区域内识别十字…');try{const r=await api('/api/detect',b);points=r.centers;machineN=points.length;detectSHA=r.sha256;$('boxok').checked=false;$('groups').value=points.length===4?'1,2,3,4':'';$('rejected').value='';draw();message('检出 '+points.length+' 个候选。'+r.note+'\n请按原图确认测量组总数，必要时补点或明确排除误检。')}finally{$('detect').disabled=false}});
$('pending').onclick=()=>run(async()=>{const b=base();if(!b.selected)throw Error('请选择提示图，或用跳过按钮');const r=await api('/api/save',b);const name=cur.image;await reload();choose(entries.find(e=>e.image===name));$('path').textContent='已保存到 '+r.config_path;message('已保存选图与区域，分组尚未完成，自动排序不会放行。','ok')});
$('save').onclick=()=>run(async()=>{if(!$('boxok').checked||!detectSHA)throw Error('先检测并核对分组，再勾选确认框');const r=await api('/api/save',{...base(),centers:points,groups:parseGroups(),rejected:parseIds($('rejected').value),expected_groups:Number($('expected').value),boxes_confirmed:true,sha256:detectSHA,point_source:points.length>machineN?'human_corrected':'machine'});const name=cur.image;await reload();choose(entries.find(e=>e.image===name));$('path').textContent='已保存到 '+r.config_path;message('已保存前处理确认；不是真值标注。','ok')});
$('skip').onclick=()=>run(async()=>{const b=base();const r=await api('/api/save',{pid:b.pid,image:b.image,selected:false});const name=cur.image;await reload();choose(entries.find(e=>e.image===name));$('path').textContent='已保存到 '+r.config_path;message('此图已跳过，不进入检测。','ok')});
$('extract').onclick=()=>run(async()=>{$('extract').disabled=true;try{const r=await api('/api/extract',{pid:$('pid').value});await reload();message('导出 '+r.n_candidates+' 张嵌入图供人工选择，没有自动确认参照。')}finally{$('extract').disabled=false}});$('pid').onchange=()=>run(reload);
run(async()=>{const d=await get('/api/patients');d.pids.forEach(p=>{const o=document.createElement('option');o.value=p;o.textContent=p;$('pid').appendChild(o)});await reload()});
</script></body></html>'''


def make_server(patient_root, pids, port=0):
    dirs = {pid: patients.safe_pid_dir(patient_root, pid) for pid in pids}
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # 不记录带 token 的 URL 或影像路径。
            pass

        def send(self, status, content, content_type="application/json; charset=utf-8"):
            data = content.encode("utf-8") if isinstance(content, str) else content
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def reply(self, status, result):
            self.send(status, json.dumps(result, ensure_ascii=False, allow_nan=False))

        def authorized(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            host = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != host:
                self.reply(403, {"error": "仅允许本机原始地址"})
                return None
            if not secrets.compare_digest(q.get("token", [""])[0], token):
                self.reply(403, {"error": "缺少本地复核令牌"})
                return None
            return u, q

        def directory(self, pid):
            if pid not in dirs:
                raise ValueError("患者不在本次复核范围")
            return dirs[pid]

        def do_GET(self):
            auth = self.authorized()
            if auth is None:
                return
            u, q = auth
            try:
                if u.path == "/":
                    self.send(200, PAGE, "text/html; charset=utf-8")
                elif u.path == "/api/patients":
                    self.reply(200, {"pids": list(dirs)})
                elif u.path == "/api/list":
                    self.reply(200, {"images": reference.candidate_images(self.directory(q.get("pid", [""])[0]))})
                elif u.path == "/image":
                    d = self.directory(q.get("pid", [""])[0])
                    name = q.get("image", [""])[0]
                    allowed = {i["image"] for i in reference.candidate_images(d)}
                    if name not in allowed:
                        raise ValueError("图像不在候选列表")
                    p = reference.resolve_image(d, name)
                    # 本机页面仅展示经过解码的 PNG，避免解释任意文件内容。
                    import cv2
                    ok, buf = cv2.imencode(".png", cv2.imread(str(p)))
                    if not ok:
                        raise ValueError("图像解码失败")
                    self.send(200, buf.tobytes(), "image/png")
                else:
                    self.reply(404, {"error": "不存在的页面"})
            except (ValueError, FileNotFoundError, OSError) as e:
                self.reply(400, {"error": str(e)})

        def do_POST(self):
            auth = self.authorized()
            if auth is None:
                return
            u, _ = auth
            origin = self.headers.get("Origin")
            expected_origin = f"http://127.0.0.1:{self.server.server_port}"
            if (not secrets.compare_digest(self.headers.get("X-Review-Token", ""), token)
                    or (origin is not None and origin != expected_origin)):
                self.reply(403, {"error": "禁止跨站写入"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 200_000:
                    raise ValueError("请求大小非法")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("请求必须是对象")
                d = self.directory(payload.pop("pid", None))
                if u.path == "/api/extract":
                    result = reference.prepare_candidates(d)
                elif u.path == "/api/detect":
                    result = reference.detect_review(d, **payload)
                elif u.path == "/api/save":
                    result = reference.save_review(d, **payload)
                else:
                    self.reply(404, {"error": "不存在的操作"})
                    return
                self.reply(200, result)
            except (ValueError, TypeError, FileNotFoundError, OSError) as e:
                self.reply(400, {"error": str(e)})

    server = HTTPServer(("127.0.0.1", port), Handler)
    return server, f"http://127.0.0.1:{server.server_port}/?token={token}"


def main(patient_root=None, pids=None, port=8765):
    server, url = make_server(patient_root or ROOT / "data" / "patients", pids or ["P001"], port)
    print(url, flush=True)
    print("仅本机复核。按 Ctrl+C 结束；原始图像、报告和旧标注不会被覆盖。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本机医生提示图/ROI/四点组复核")
    parser.add_argument("pids", nargs="+", help="待人工复核的患者编号")
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "patients")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    main(args.root, args.pids, args.port)

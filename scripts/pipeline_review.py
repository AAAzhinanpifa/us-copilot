"""文件夹流水线结果查看页（本机 HTTP，不上传任何影像）。

用法：python scripts/pipeline_review.py [--root data/_qc/folder_pipeline] [--port 8767]

- 读 <root>/<文件夹>/report.json 与报告里列出的原图（只允许读报告白名单内的图）；
- 按文件夹切换；逐对看测量帧 / 无十字孪生帧 / 差分，叠加检出标记与四标记框；
- 两标记：人在孪生帧上拖框并显式确认 → 写回报告 human_box（来源固定 human_box，
  禁止由端点推框），状态 two_marks_pending → human_box_ready；
- 无提示候选面板：读 <root>/candidates/<文件夹>.json（无文件时提示"尚未生成机器候选"），
  按候选 id 白名单展示**原始无十字图**；机器框直接分割草稿（不逐张确认机器框），
  橙色=机器候选框，绿色=分割轮廓（读 JSON），蓝色虚线=人工修改框；
  人只在最后统一审查：接受草稿 / 修改框（可选）/ 无病灶 / 不可标 / 退回重试。
  未终审草稿（needs_final_review / human_edit_requested）不算人工完成。
- 可对就绪项分割（label 必选；输入文件夹不在 data/patients/ 下须勾选允许写入）。
只写 <root> 下的报告；不改原图。仅监听 127.0.0.1，令牌 + Host 校验。
"""
import argparse
import json
import secrets
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import pipeline_review  # noqa: E402

DEFAULT_REPORT_ROOT = ROOT / "data" / "_qc" / "folder_pipeline"
DIFF_GAIN = 8

PAGE = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>流水线结果 · 本机查看</title>
<style>
body{margin:0;font:14px/1.5 -apple-system,sans-serif;background:#f4f6f8;color:#1b2830}
header{padding:12px 20px;background:#fff;border-bottom:1px solid #d5dee6}
main{display:grid;grid-template-columns:270px 1fr 340px;gap:12px;padding:12px}
section{background:#fff;border:1px solid #d5dee6;border-radius:10px;padding:12px;min-width:0}
button,select{font:inherit;padding:6px 10px;border:1px solid #b7c6d2;border-radius:6px;background:#fff;cursor:pointer}
button.primary{background:#175faa;color:#fff;border-color:#175faa}
button.danger{background:#b3261e;color:#fff;border-color:#b3261e}
button:disabled{opacity:.45;cursor:not-allowed}
.item{display:block;width:100%;text-align:left;margin:3px 0;font-size:12px}
.item.on{border-color:#175faa;background:#eaf4ff}
canvas{max-width:100%;border:1px solid #d5dee6;cursor:crosshair;touch-action:none}
.msg{white-space:pre-wrap;background:#f3f7fa;padding:8px;border-radius:6px;font-size:12px}
.tag{display:inline-block;padding:0 6px;border-radius:8px;font-size:11px;background:#e5ecf2}
.warn{color:#8a4b12} pre{white-space:pre-wrap;font-size:11px;background:#f7f9fb;padding:6px;border-radius:6px;max-height:260px;overflow:auto}
</style></head><body>
<header><b>流水线结果</b> · 机器候选，未经真值验证。两标记不自动出框：请在<b>无十字孪生帧</b>上拖出病灶外缘框后确认。仅本机，不上传。</header>
<main>
<section><b>文件夹</b><div id="folders"></div><hr><b>配对</b><div id="pairs"></div></section>
<section>
<p><button data-v="measured" class="view">带十字帧</button> <button data-v="clean_twin" class="view">无十字孪生帧</button>
<button data-v="diff" class="view">差分</button> <label><input type="checkbox" id="ovl" checked> 叠加标记</label></p>
<canvas id="c" width="640" height="480"></canvas><p class="msg" id="msg">选择一个文件夹。</p></section>
<section>
<div id="detail">—</div>
<div id="boxbar" style="display:none">
<p>框：<span id="boxtxt">未画</span></p>
<p><button id="clearbox">清除</button> <button class="primary" id="confirm" disabled>确认这个框（来源=人拉框）</button></p>
<p class="warn">框按可疑外缘画（含浸润区）。拖完不等于确认，必须点确认才写入。</p></div>
<hr><b>分割就绪项</b>
<p><select id="label"><option value="">选 label</option><option>mass</option><option>cystic</option><option>mixed</option></select>
<label><input type="checkbox" id="ext"> 允许写入输入文件夹</label></p>
<p><button id="seg">对已就绪项分割</button></p>
</section>
</main>
<!-- 无提示候选面板：与配对浏览并存；机器框直接分割草稿，人只在最后统一审查 -->
<section id="unprompted" style="margin:12px;display:none">
<b>无提示候选（机器定位器 → 直接分割草稿）</b> <span class="tag" id="unprompted_meta"></span>
<p class="warn"><b>机器草稿，待最终统一审查</b>。颜色含义：<span style="color:#ef6c00">橙色</span>=机器候选框（来源 machine_box）；
<span style="color:#2e9e5b">绿色</span>=分割轮廓（读 JSON）；
<span style="color:#1976d2">蓝色虚线</span>=人工修改框（human_edit_requested，不自动覆盖已有人工改动）。
主流程：点"生成/更新无提示草稿"→ 逐张终审：接受草稿 / 修改框（可选）/ 无病灶 / 不可标 / 退回重试。
机器只自动排除彩色图；文字报告/黑边图不自动排除，看着不对直接"删除草稿"（移入隔离目录可恢复，原图不删）。
真实影像只在本机，不上传。未终审草稿不算人工完成。</p>
<div id="cand_empty" class="msg">尚未生成机器候选（<span id="cand_path">candidates/&lt;dir&gt;.json</span>）。</div>
<p><button id="cand_seg" class="primary">生成/更新无提示草稿</button>
<span class="tag">label 用右侧下拉</span>
<label><input type="checkbox" id="cand_ext"> 允许写入输入文件夹</label>
<span id="cand_queue" class="tag"></span></p>
<div style="display:flex;gap:12px;flex-wrap:wrap">
  <div style="width:320px"><div id="cand_list"></div></div>
  <div>
    <canvas id="cc" width="480" height="360" style="display:none"></canvas>
    <p id="cand_info" class="msg"></p>
    <div id="cand_bar" style="display:none">
      <button id="cand_accept" class="primary">接受草稿（不改动几何）</button>
      <button id="cand_edit" disabled>提交修改框（可选）</button>
      <button id="cand_no_lesion">无病灶</button>
      <button id="cand_skip">不可标</button>
      <button id="cand_retry">退回重试</button>
      <button id="cand_delete" class="danger">删除草稿（可恢复）</button>
    </div>
  </div>
</div>
</section>
<script>
const token=new URLSearchParams(location.search).get("token");
const $=id=>document.getElementById(id);
let folders=[],cur=null,rep=null,pi=null,view="measured",img=new Image(),box=null,drag=null;
let cands=[],cand=null,cimg=new Image(),cbox=null,cdrag=null;
async function api(path,body){
  const r=await fetch(path+(path.includes("?")?"&":"?")+"token="+encodeURIComponent(token),{method:body?"POST":"GET",headers:body?{"Content-Type":"application/json","X-Review-Token":token}:{},body:body?JSON.stringify(body):undefined});
  const d=await r.json(); if(!r.ok) throw Error(d.error||"失败"); return d;
}
const short=p=>p?p.split("/").pop():"—";
function pairObj(){return rep&&pi!=null?rep.pairs[pi]:null}
function twoEntry(){const p=pairObj();if(!p||!p.measured)return null;return (rep.two_marks_pending||[]).find(t=>t.measured===p.measured)||null}
function draw(){
  const c=$("c"),x=c.getContext("2d");x.clearRect(0,0,c.width,c.height);if(!pairObj()||!img.naturalWidth)return;
  x.drawImage(img,0,0);const u=Math.max(1,c.width/700),p=pairObj();
  if($("ovl").checked){
    (p.marks||[]).forEach(m=>{const col=m.kind==="cross"?"#e53935":(m.kind==="text"?"#9aa7b1":(m.kind==="ui_repeat"?"#8e44ad":"#f39c12"));
      x.strokeStyle=col;x.lineWidth=2*u;x.beginPath();x.arc(m.center[0],m.center[1],(m.kind==="cross"?14:8)*u,0,6.3);x.stroke();});
    const d4=(rep.four_marks_drafts||[]).find(d=>d.measured===p.measured);
    if(d4){x.strokeStyle="#2e9e5b";x.lineWidth=2*u;const b=d4.box;x.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);}
    const t=twoEntry();
    if(t){x.strokeStyle="#f1c40f";x.lineWidth=2*u;x.beginPath();x.moveTo(...t.endpoints[0]);x.lineTo(...t.endpoints[1]);x.stroke();
      if(t.human_box){x.strokeStyle="#1976d2";x.setLineDash([6*u,4*u]);const b=t.human_box.box;x.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);x.setLineDash([]);}}
  }
  if(box){x.strokeStyle="#00acc1";x.lineWidth=2*u;x.strokeRect(box[0],box[1],box[2]-box[0],box[3]-box[1]);}
}
function showDetail(){
  const p=pairObj(),t=twoEntry();
  const lines=[];if(!p){$("detail").textContent="—";$("boxbar").style.display="none";return;}
  lines.push("状态: "+p.status+(p.classification?" / "+p.classification:""));
  lines.push("测量帧: "+short(p.measured)+"\n孪生帧: "+short(p.clean_twin)+"\nΔt: "+p.dt_s+" s");
  if(p.side_strength)lines.push("十字证据 测量/孪生: "+p.side_strength.measured+" / "+p.side_strength.clean_twin+(p.side_strength.swapped?"（已改判）":""));
  if(p.grouping)lines.push("分组: 矩形判据="+p.grouping.unique+" 相交径="+p.grouping.crossing_lines);
  if(p.diff)lines.push("差异占比: "+p.diff.frac_gt12);
  if(t&&t.human_box)lines.push("人拉框: ["+t.human_box.box.join(",")+"] 已确认 "+t.human_box.confirmed_at+(t.human_box.endpoints_inside?"":"（端点不全在框内）"));
  if(t&&t.segment_result)lines.push("分割: "+t.segment_result.status+" "+(t.json_path||""));
  const nr=(rep.needs_review||[]).filter(n=>n.pair&&n.pair.some(q=>q&&(q===p.measured||short(q)===short(p.measured)||short(q)===short(p.clean_twin))));
  nr.forEach(n=>lines.push("待复核: "+n.reasons.join(", ")));
  $("detail").innerHTML="<pre></pre>";$("detail").firstChild.textContent=lines.join("\n");
  $("boxbar").style.display=t?"block":"none";
  if(t){box=t.human_box?t.human_box.box.slice():null;}
  $("boxtxt").textContent=box?"["+box.join(", ")+"]":"未画";$("confirm").disabled=!box;
}
function loadImg(){
  if(!pairObj()||!pairObj().measured){img=new Image();draw();return;}
  const v=(view==="diff")?"diff":view;
  img=new Image();img.onload=()=>{$("c").width=img.naturalWidth;$("c").height=img.naturalHeight;draw();};
  img.src="/image?token="+encodeURIComponent(token)+"&dir="+encodeURIComponent(cur.dir)+"&pair="+pi+"&view="+v;
}
function selectPair(i){pi=i;box=null;showDetail();loadImg();
  document.querySelectorAll(".pairbtn").forEach(b=>b.classList.toggle("on",Number(b.dataset.i)===i));}
function listPairs(){
  const wrap=$("pairs");wrap.replaceChildren();
  rep.pairs.forEach((p,i)=>{const b=document.createElement("button");b.className="item pairbtn";b.dataset.i=i;
    b.textContent=(p.classification||p.status)+" · "+short(p.measured||p.image_a);b.onclick=()=>selectPair(i);wrap.appendChild(b);});
  const info=document.createElement("div");info.className="msg";
  info.textContent="彩色排除 "+rep.excluded_color.length+"；无孪生 "+rep.no_twin.length+"；差一点的候选对 "+(rep.rejected_pairs||[]).length+"；折叠副本 "+(rep.duplicates_folded||[]).length;
  wrap.appendChild(info);
}
async function openFolder(f){
  cur=f;rep=await api("/api/folder?dir="+encodeURIComponent(f.dir));
  document.querySelectorAll(".fold").forEach(b=>b.classList.toggle("on",b.dataset.dir===f.dir));
  listPairs();const first=rep.pairs.findIndex(p=>p.status==="paired");
  $("msg").textContent=f.folder_id+" · "+rep.status+"\n来源："+rep.source_dir;
  if(rep.pairs.length)selectPair(first>=0?first:0);else{pi=null;showDetail();draw();}
  cand=null;cbox=null;loadCandidates();
}
async function reloadFolders(keep){
  folders=(await api("/api/folders")).folders;const el=$("folders");el.replaceChildren();
  folders.forEach(f=>{const b=document.createElement("button");b.className="item fold";b.dataset.dir=f.dir;
    b.textContent=f.folder_id+" · "+f.status+" · 四"+f.n_four_marks+" 两"+f.n_two_marks_boxed+"/"+f.n_two_marks
      +" 复核"+f.n_needs_review+" 无提示"+f.n_unprompted_reviewed+"/"+f.n_unprompted_candidates;
    b.onclick=()=>openFolder(f);el.appendChild(b);});
  const k=folders.find(f=>f.dir===keep)||folders[0];if(k)await openFolder(k);
}
// --- 无提示候选面板（机器直分 + 最终统一审查；候选 id 白名单取原始无十字图）---
const CSTATE={machine_candidate:"机器候选（未分割）",needs_final_review:"机器草稿·待终审",
  human_accepted:"已接受（人工终审）",human_edit_requested:"已请求修改框（待人工改）",
  no_lesion:"无病灶（人工否定）",skip_unannotatable:"不可标（人工否定）",
  human_deleted:"已删除草稿（隔离可恢复）",human_box_ready:"人确认框（兼容旧动作）"};
async function loadCandidates(){
  if(!cur)return;
  try{
    const d=await api("/api/candidates?dir="+encodeURIComponent(cur.dir));
    cands=d.candidates;
    $("unprompted").style.display="block";
    $("cand_empty").style.display=cands.length?"none":"block";
    $("cand_empty").textContent=d.message||"尚未生成机器候选。";
    $("cand_meta").textContent=d.detector?("detector: "+JSON.stringify(d.detector)):"";
    const s=d.unprompted_summary||{};
    $("cand_queue").textContent=s.queue_status?("队列: "+s.queue_status+"  已分割 "+(s.n_segmented||0)+"/"+(s.n_candidates||0)):"";
    const el=$("cand_list");el.replaceChildren();
    cands.forEach(c=>{const b=document.createElement("button");b.className="item candbtn";b.dataset.id=c.id;
      b.textContent=c.id+" · "+short(c.image)+" · score="+(c.score??"—")+" · "+(CSTATE[c.state]||c.state);
      b.onclick=()=>selectCandidate(c.id);el.appendChild(b);});
    $("cand_info").textContent="机器草稿待终审：接受/修改/无病灶/不可标/退回重试。未终审不算人工完成。";
  }catch(e){cands=[];$("unprompted").style.display="block";
    $("cand_empty").style.display="block";$("cand_empty").textContent="候选读取失败："+e.message;}
}
async function loadCandContour(){
  if(!cand)return [];
  try{const d=await api("/api/candidate-contour?dir="+encodeURIComponent(cur.dir)+"&id="+encodeURIComponent(cand.id));
    return d.shapes||[];}catch(e){return [];}
}
async function drawCand(){
  const c=$("cc"),x=c.getContext("2d");x.clearRect(0,0,c.width,c.height);
  if(!cand||!cimg.naturalWidth)return;
  x.drawImage(cimg,0,0);const u=Math.max(1,c.width/700);
  const shapes=await loadCandContour();
  shapes.forEach(s=>{x.strokeStyle="#2e9e5b";x.lineWidth=2*u;x.beginPath();
    (s.points||[]).forEach((p,i)=>{if(i===0)x.moveTo(p[0],p[1]);else x.lineTo(p[0],p[1]);});x.closePath();x.stroke();});
  if(cand.machine_box||cand.box){const b=(cand.machine_box?cand.machine_box.box:cand.box);
    x.strokeStyle="#ef6c00";x.lineWidth=2*u;x.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);}
  if(cand.human_box){x.strokeStyle="#1976d2";x.setLineDash([6*u,4*u]);const b=cand.human_box.box;
    x.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);x.setLineDash([]);}
  if(cbox){x.strokeStyle="#00acc1";x.lineWidth=2*u;x.strokeRect(cbox[0],cbox[1],cbox[2]-cbox[0],cbox[3]-cbox[1]);}
}
function selectCandidate(id){
  cand=cands.find(c=>c.id===id)||null;cbox=null;
  document.querySelectorAll(".candbtn").forEach(b=>b.classList.toggle("on",b.dataset.id===id));
  if(!cand){$("cc").style.display="none";$("cand_bar").style.display="none";return;}
  $("cc").style.display="block";$("cand_bar").style.display="block";
  const locked=cand.state==="no_lesion"||cand.state==="skip_unannotatable"||cand.state==="human_deleted";
  $("cand_accept").disabled=locked||cand.state==="human_accepted";
  $("cand_edit").disabled=true;
  $("cand_no_lesion").disabled=locked;$("cand_skip").disabled=locked;
  $("cand_retry").disabled=cand.state==="machine_candidate"||locked;
  $("cand_delete").disabled=locked;
  $("cand_info").textContent=cand.id+"  "+(CSTATE[cand.state]||cand.state)
    +"  机器框="+JSON.stringify(cand.machine_box?cand.machine_box.box:cand.box)
    +"\nscore="+cand.score+(cand.candidate_mask_path?"  候选掩膜="+cand.candidate_mask_path:"")
    +"\n原始无十字图："+cand.image
    +(cand.segment_result?("\n分割: "+cand.segment_result.status+"  "+(cand.json_path||"")):"")
    +(cand.reviewed_at?("\n终审: "+cand.reviewed_at+" "+(cand.reviewer||"")):"");
  cimg=new Image();cimg.onload=()=>{$("cc").width=cimg.naturalWidth;$("cc").height=cimg.naturalHeight;drawCand();};
  cimg.src="/api/candidate-image?token="+encodeURIComponent(token)+"&dir="+encodeURIComponent(cur.dir)+"&id="+encodeURIComponent(id);
}
const cpos=e=>{const c=$("cc"),r=c.getBoundingClientRect();return[Math.round((e.clientX-r.left)*c.width/r.width),Math.round((e.clientY-r.top)*c.height/r.height)];};
$("cc").onmousedown=e=>{if(!cand||cand.state==="no_lesion"||cand.state==="skip_unannotatable")return;cdrag=cpos(e);cbox=null;};
$("cc").onmousemove=e=>{if(!cdrag)return;const q=cpos(e);cbox=[Math.min(cdrag[0],q[0]),Math.min(cdrag[1],q[1]),Math.max(cdrag[0],q[0]),Math.max(cdrag[1],q[1])];drawCand();};
window.addEventListener("mouseup",()=>{if(!cdrag)return;cdrag=null;$("cand_edit").disabled=!cbox;});
async function reviewCand(action,boxVal){
  if(!cand)return;
  const what={accept:"接受这份机器分割草稿（不改动几何）",edit_box:"提交你新拖的修改框（保留旧机器框，不自动覆盖已有人工改动）",
    no_lesion:"判定这张图没有病灶（JSON 不删，仅记状态）",skip_unannotatable:"判定这张图不可标",
    retry:"退回待重试（已有 JSON 不覆盖）"};
  if(!window.confirm(what[action]+"？人工终审决定会写入报告。"))return;
  try{
    await api("/api/review-candidate",{dir:cur.dir,id:cand.id,action,box:boxVal||null,confirmed:true});
    const keep=cand.id;await reloadFolders(cur.dir);await loadCandidates();selectCandidate(keep);
    $("msg").textContent="终审已写入："+action;
  }catch(e){$("msg").textContent=e.message;}
}
$("cand_accept").onclick=()=>reviewCand("accept",null);
$("cand_edit").onclick=()=>reviewCand("edit_box",cbox);
$("cand_no_lesion").onclick=()=>reviewCand("no_lesion",null);
$("cand_skip").onclick=()=>reviewCand("skip_unannotatable",null);
$("cand_retry").onclick=()=>reviewCand("retry",null);
$("cand_delete").onclick=async()=>{
  if(!cand)return;
  const id=cand.id;
  const reason=window.prompt("删除这份机器草稿（JSON/AI 基线/掩膜移入 _deleted_drafts_<日期>/，可恢复；原图不删）。原因（可留空）：","");
  if(reason===null)return;                    // 取消
  if(!window.confirm("确定删除草稿 "+id+"？原图不会删，草稿移入本机隔离目录可恢复。"))return;
  try{
    const r=await api("/api/delete-candidate",{dir:cur.dir,id,reviewer:"本机审核",reason});
    await reloadFolders(cur.dir);await loadCandidates();
    $("msg").textContent="草稿已移入隔离目录："+JSON.stringify(r.moved||[]);
  }catch(e){$("msg").textContent=e.message;}
};
$("cand_seg").onclick=async()=>{
  const l=$("label").value;if(!l){$("msg").textContent="先选 label。";return;}
  try{const r=await api("/api/segment-unprompted",{dir:cur.dir,label:l,
    allow_external_write:$("cand_ext").checked});
    await reloadFolders(cur.dir);await loadCandidates();
    $("msg").textContent="无提示草稿："+JSON.stringify(r.unprompted_summary||r);
  }catch(e){$("msg").textContent=e.message;}};
document.querySelectorAll(".view").forEach(b=>b.onclick=()=>{view=b.dataset.v;loadImg();});
$("ovl").onchange=draw;
const pos=e=>{const c=$("c"),r=c.getBoundingClientRect();return[Math.round((e.clientX-r.left)*c.width/r.width),Math.round((e.clientY-r.top)*c.height/r.height)];};
$("c").onmousedown=e=>{if(!twoEntry())return;drag=pos(e);box=null;};
$("c").onmousemove=e=>{if(!drag)return;const q=pos(e);box=[Math.min(drag[0],q[0]),Math.min(drag[1],q[1]),Math.max(drag[0],q[0]),Math.max(drag[1],q[1])];draw();};
window.onmouseup=()=>{if(!drag)return;drag=null;$("boxtxt").textContent=box?"["+box.join(", ")+"]":"未画";$("confirm").disabled=!box;};
$("clearbox").onclick=()=>{box=null;$("boxtxt").textContent="未画";$("confirm").disabled=true;draw();};
$("confirm").onclick=async()=>{const t=twoEntry();if(!t||!box)return;
  if(!window.confirm("确认这个框是你按可疑外缘亲自画的？确认后会写入报告（来源=人拉框）。"))return;
  try{await api("/api/human_box",{dir:cur.dir,measured:t.measured,box,confirmed:true});await reloadFolders(cur.dir);$("msg").textContent="已写入人拉框。";}
  catch(e){$("msg").textContent=e.message;}};
$("seg").onclick=async()=>{const l=$("label").value;if(!l){$("msg").textContent="先选 label。";return;}
  try{const r=await api("/api/segment",{dir:cur.dir,label:l,allow_external_write:$("ext").checked});
    await reloadFolders(cur.dir);$("msg").textContent="分割："+JSON.stringify(r);}catch(e){$("msg").textContent=e.message;}};
reloadFolders();
</script></body></html>'''


def make_server(report_root: Path, port: int = 8767):
    token = secrets.token_urlsafe(24)
    report_root = Path(report_root).resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send_body(self, status, content, content_type):
            data = content if isinstance(content, bytes) else content.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def json(self, status, payload):
            self.send_body(status, json.dumps(payload, ensure_ascii=False),
                           "application/json; charset=utf-8")

        def gate(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.json(403, {"error": "仅本机"})
                return None
            if not secrets.compare_digest(q.get("token", [""])[0], token):
                self.json(403, {"error": "令牌不对"})
                return None
            return u, q

        def do_GET(self):
            auth = self.gate()
            if auth is None:
                return
            u, q = auth
            try:
                if u.path == "/":
                    self.send_body(200, PAGE, "text/html; charset=utf-8")
                elif u.path == "/api/folders":
                    self.json(200, {"folders": pipeline_review.list_folder_reports(report_root)})
                elif u.path == "/api/folder":
                    report, _ = pipeline_review.load_report(report_root, q.get("dir", [""])[0])
                    self.json(200, report)
                elif u.path == "/image":
                    report, _ = pipeline_review.load_report(report_root, q.get("dir", [""])[0])
                    paths = pipeline_review.pair_images(report, int(q.get("pair", ["-1"])[0]))
                    self.send_body(200, render_view(paths, q.get("view", [""])[0]), "image/png")
                elif u.path == "/api/candidates":
                    # 无提示候选队列：无候选文件时返回空列表+明确提示（不是报错）。
                    # 若报告还没有 unprompted_candidates 而候选文件存在，先幂等注入再回读。
                    report, rp = pipeline_review.load_report(report_root, q.get("dir", [""])[0])
                    cp = report_root / "candidates" / (rp.parent.name + ".json")
                    if not report.get("unprompted_candidates") and cp.is_file():
                        pipeline_review.add_detector_candidates(rp, cp)
                        report = pipeline_review._read(rp)
                    payload = {"candidates": report.get("unprompted_candidates", []),
                               "detector": report.get("detector"),
                               "unprompted_summary": report.get("unprompted_summary")}
                    if not payload["candidates"]:
                        payload["message"] = "尚未生成机器候选（" + cp.name + "）。机器框将直接分割草稿，待人终审。"
                    self.json(200, payload)
                elif u.path == "/api/candidate-contour":
                    # 终审叠加分割轮廓：读候选已产出的 labelme JSON（只读，不改文件）
                    report, _ = pipeline_review.load_report(report_root, q.get("dir", [""])[0])
                    path = pipeline_review.unprompted_image(report, q.get("id", [""])[0])
                    cand = next(c for c in report.get("unprompted_candidates", [])
                                if c.get("id") == q.get("id", [""])[0])
                    shapes = []
                    jp = cand.get("json_path") or str(Path(path).with_suffix(".json"))
                    if Path(jp).is_file():
                        try:
                            shapes = json.loads(Path(jp).read_text(encoding="utf-8")).get("shapes", [])
                        except (OSError, ValueError):
                            shapes = []
                    self.json(200, {"shapes": [{"label": s.get("label"), "points": s.get("points")}
                                               for s in shapes]})
                elif u.path == "/api/candidate-image":
                    # 白名单：只按候选 id 取原始无十字图，不接受任意路径/带十字替代图
                    report, _ = pipeline_review.load_report(report_root, q.get("dir", [""])[0])
                    path = pipeline_review.unprompted_image(report, q.get("id", [""])[0])
                    img = cv2.imread(path, cv2.IMREAD_COLOR)
                    if img is None:
                        raise ValueError("读不到候选图")
                    ok, buf = cv2.imencode(".png", img)
                    if not ok:
                        raise ValueError("图像编码失败")
                    self.send_body(200, buf.tobytes(), "image/png")
                else:
                    self.json(404, {"error": "没有这个页面"})
            except (KeyError, ValueError, OSError) as exc:
                self.json(400, {"error": str(exc)})

        def do_POST(self):
            auth = self.gate()
            if auth is None:
                return
            u, _ = auth
            if not secrets.compare_digest(self.headers.get("X-Review-Token", ""), token):
                self.json(403, {"error": "禁止写入"})
                return
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                _, rp = pipeline_review.load_report(report_root, payload.get("dir", ""))
                if u.path == "/api/human_box":
                    rec = pipeline_review.save_human_box(
                        rp, payload["measured"], payload["box"],
                        confirmed=payload.get("confirmed") is True)
                    self.json(200, rec)
                elif u.path == "/api/review-candidate":
                    self.json(200, pipeline_review.review_unprompted(
                        rp, payload.get("id", ""), payload.get("action", ""),
                        box=payload.get("box"),
                        confirmed=payload.get("confirmed") is True))
                elif u.path == "/api/delete-candidate":
                    self.json(200, pipeline_review.delete_draft(
                        rp, payload.get("id", ""),
                        reviewer=payload.get("reviewer") or "",
                        reason=payload.get("reason") or ""))
                elif u.path == "/api/segment-unprompted":
                    # 主入口：机器框直接分割草稿（无需逐张确认），人最后统一审查
                    self.json(200, pipeline_review.segment_unprompted(
                        rp, payload.get("label", ""),
                        allow_external_write=payload.get("allow_external_write") is True))
                elif u.path == "/api/segment":
                    self.json(200, pipeline_review.segment_ready(
                        rp, payload.get("label", ""),
                        allow_external_write=payload.get("allow_external_write") is True))
                else:
                    self.json(404, {"error": "没有这个接口"})
            except (KeyError, ValueError, OSError, json.JSONDecodeError) as exc:
                self.json(400, {"error": str(exc)})

    server = HTTPServer(("127.0.0.1", port), Handler)
    return server, f"http://127.0.0.1:{server.server_port}/?token={token}"


def render_view(paths: dict, view: str) -> bytes:
    """measured / clean_twin 原样输出 PNG；diff = |测量帧-孪生帧| 灰度放大。"""
    if view in ("measured", "clean_twin"):
        img = cv2.imread(str(paths[view]), cv2.IMREAD_COLOR)
    elif view == "diff":
        a = cv2.imread(str(paths["measured"]), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(paths["clean_twin"]), cv2.IMREAD_GRAYSCALE)
        if a is None or b is None or a.shape != b.shape:
            raise ValueError("读不到图像或两帧尺寸不同")
        d = np.abs(a.astype(np.int16) - b.astype(np.int16)) * DIFF_GAIN
        img = np.clip(d, 0, 255).astype(np.uint8)
    else:
        raise ValueError("view 只能是 measured/clean_twin/diff")
    if img is None:
        raise ValueError("读不到图像")
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("图像编码失败")
    return buf.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_REPORT_ROOT,
                        help="报告根目录（其下 <文件夹>/report.json）")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    server, url = make_server(args.root, args.port)
    print(url, flush=True)
    print(f"报告来自 {args.root}；人拉框写回对应 report.json。Ctrl+C 结束。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

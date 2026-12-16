"use strict";
const el = id => document.getElementById(id);
const stages = {preflight:"驗證 Edge 與模型", plain_send:"正在傳送明文圖片",
  plain_done:"已收到明文推論結果", setup:"正在建立 CKKS 工作階段", encrypt:"正在加密圖片",
  transfer:"HTTPS 傳送密文，等待 Edge 運算", decrypt:"已收到密文回覆，正在解密",
  timing:"已完成解密", result:"推論完成", failed:"推論中斷"};
const ms = n => n.toLocaleString("zh-TW",{maximumFractionDigits:2})+" ms";
const kib = bytes => (bytes/1024).toFixed(2)+" KiB";
let samples = [], busy = false;

function controls() {
  const i = el("index").selectedIndex;
  el("run").disabled = busy || !samples.length;
  el("index").disabled = busy;
  el("prev").disabled = busy || i <= 0;
  el("next").disabled = busy || i >= samples.length-1;
}
function clearRun() {
  for (const id of ["bytes","edge","total","pred","plain","plainUp","plainDown","plainEdge",
                    "plainTotal","plainRemote","heUp","heDown","heRemote"]) el(id).textContent="—";
  el("verdict").textContent="等待推論";
  el("match").textContent="尚無結果";
  for (const id of ["ranking","error"]) el(id).textContent="";
  el("hex").textContent="等待密文";
  el("times").textContent="執行後顯示本次量測值。";
  el("log").replaceChildren();
  el("diagram").dataset.motion="";
  document.querySelectorAll(".phases span").forEach(x=>x.classList.remove("on"));
}
function preview() {
  const i=el("index").selectedIndex, sample=samples[i];
  clearRun();
  el("truth").textContent=sample.label;
  el("sampleTag").textContent="EMNIST / "+String(i).padStart(3,"0");
  const ctx=el("glyph").getContext("2d"), img=ctx.createImageData(28,28);
  sample.pixels.forEach((v,j)=>img.data.set([225,247,212,v],4*j));
  ctx.putImageData(img,0,0);
  el("state").textContent="等待執行";
  controls();
}
el("index").onchange=preview;
for(const [id,step] of [["prev",-1],["next",1]]) el(id).onclick=()=>{
  el("index").selectedIndex+=step;preview();
};
function record(text) {
  const li=document.createElement("li"), stamp=document.createElement("time");
  stamp.textContent=new Date().toLocaleTimeString("zh-TW",{hour12:false});
  li.append(stamp,text);el("log").append(li);el("log").scrollTop=el("log").scrollHeight;
}
function render(e) {
  const stage=e.stage;
  el("state").textContent=stages[stage];
  record(stage==="failed"?e.message:stages[stage]);
  el("diagram").dataset.motion=({plain_send:"send",plain_done:"return",setup:"send",transfer:"send",decrypt:"return"})[stage] || "";
  const phase=["plain_send","setup","encrypt","transfer","decrypt"].indexOf(stage);
  if(phase>=0) document.querySelectorAll(".phases span").forEach((v,i)=>v.classList.toggle("on",i<=phase));
  if(stage==="plain_done"){
    el("plainUp").textContent=kib(e.upload_bytes);
    el("plainDown").textContent=kib(e.download_bytes);
    el("plainEdge").textContent=ms(e.edge_ms);
    el("plainTotal").textContent=ms(e.total_ms);
    el("plainRemote").textContent=e.prediction;
  }
  if(stage==="encrypt") el("times").textContent="工作階段 "+ms(e.setup_ms);
  if(stage==="transfer"){
    el("bytes").textContent=(e.ciphertext_bytes/1024).toFixed(1)+" KiB";
    el("hex").textContent=e.hex.match(/.{1,2}/g).join(" ");
    el("times").textContent+=" · 加密 "+ms(e.encrypt_ms);
  }
  if(stage==="decrypt"){
    el("heUp").textContent=kib(e.upload_bytes);
    el("heDown").textContent=kib(e.download_bytes);
    el("edge").textContent=ms(e.edge_ms);
    el("times").textContent+=" · HTTPS 往返 "+ms(e.http_ms)+"（含 Edge） · 回傳密文 "+(e.reply_bytes/1024).toFixed(1)+" KiB";
  }
  if(stage==="timing"){
    el("total").textContent=ms(e.total_ms);
    el("times").textContent+=" · 解密 "+ms(e.decrypt_ms);
  }
  if(stage==="result"){
    el("heRemote").textContent=e.prediction;
    el("pred").textContent=e.prediction;el("plain").textContent=e.plain;
    el("verdict").textContent=e.correct?"辨識正確":"與標籤不同";
    el("match").textContent=e.match?"明文與密文一致":"明文與密文不同";
    el("error").textContent="最大分數誤差 "+e.error.toFixed(4);
    el("ranking").textContent="Top 3　"+e.top.map(([l,p])=>l+" "+(100*p).toFixed(1)+"%").join("　");
  }
  if(stage==="failed") el("verdict").textContent="請查看執行紀錄後重試";
}
el("run").onclick=async()=>{
  busy=true;controls();clearRun();el("state").textContent="送出請求";
  try {
    const response=await fetch("/api/run/"+el("index").selectedIndex,{method:"POST"});
    if(!response.ok) throw Error((await response.json()).detail);
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer="", terminal=false;
    while(true){
      const {value,done}=await reader.read();
      if(done)break;
      buffer+=value;
      const rows=buffer.split("\n");buffer=rows.pop();
      for(const row of rows){
        const event=JSON.parse(row);render(event);
        terminal=["result","failed"].includes(event.stage);
      }
    }
    if(!terminal)throw Error("資料串流中斷，請重新執行");
  } catch(error){render({stage:"failed",message:error.message});}
  finally{busy=false;controls();}
};
async function init(){
  try{
    const resp=await fetch("/api/samples");
    if(!resp.ok)throw Error("無法讀取資料集");
    samples=await resp.json();
    samples.forEach((_,i)=>el("index").add(new Option(String(i).padStart(3,"0"),i)));
    preview();
  }catch(error){el("state").textContent="載入失敗";record(error.message);controls();}
}
init();

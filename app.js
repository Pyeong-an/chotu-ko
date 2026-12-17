const by=id=>document.getElementById(id), players=[...document.querySelectorAll('audio')], links=[...document.querySelectorAll('a')];
const cases=await fetch('/cases.json').then(r=>r.json());
for(const c of cases)by('cases').add(new Option(c.id));
function reset(){
 players.forEach((p,i)=>{p.pause();if(p.src)URL.revokeObjectURL(p.src);p.removeAttribute('src');p.load();links[i].removeAttribute('href')});
 for(const el of document.querySelectorAll('[type=range]'))el.previousElementSibling.textContent=Number(el.value).toFixed(2);
 by('status').textContent='두 버전을 합성해 주세요.';
}
by('cases').onchange=()=>{const c=cases[by('cases').selectedIndex];by('text').value=c.text;by('context').value=c.context;reset()};
by('cases').onchange();
document.querySelector('main').oninput=reset;
players.forEach(p=>p.onplay=()=>players.forEach(q=>{if(p!==q)q.pause()}));
by('go').onclick=async()=>{
 reset();const controls=[...document.querySelectorAll('input,textarea,select,button')];
 controls.forEach(e=>e.disabled=true);
 try{
  for(const [i,mode] of ['original','edit'].entries()){
   by('status').textContent=(i?'수정본':'원본')+' 합성 중…';
   const data={mode,text:by('text').value,context:by('context').value,speed:+by('speed').value,shape:+by('shape').value,gliss:+by('gliss').value};
   const r=await fetch('/speak',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
   if(!r.ok)throw Error();
   players[i].src=links[i].href=URL.createObjectURL(await r.blob());
  }
  by('status').textContent='합성 완료 · 아래에서 재생하세요.';
 }catch{by('status').textContent='합성 실패 · 문장과 터미널의 오류를 확인하세요.'}
 finally{controls.forEach(e=>e.disabled=false)}
};

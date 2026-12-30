/* Offline, synthetic event harness for the locally built page. No actual browser or reviewer.
   Run only on your own trusted build. Node's vm is not a security boundary. */
'use strict';
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const page = fs.readFileSync(process.argv[2], 'utf8');
const script = page.split('<script>')[1].split('</script>')[0];
const deck = JSON.parse(script.match(/^const deck=(.*);$/m)[1]);
const downloads = [], captured = [];
let now = 0, decoded = 0;
class Target {
  constructor(){ this.handlers={}; }
  addEventListener(k, callback){ this.handlers[k]=callback; }
  emit(k){ this.handlers[k](); }
}
class Element extends Target {
  constructor(tag){ super(); this.tag=tag; this.children=[]; this.disabled=false; this.hidden=false; }
  append(...items){this.children.push(...items)}
  appendChild(item){this.append(item)}
  replaceChildren(...items){this.children=items}
  setAttribute(k,v){this[k]=v}
  remove(){}
  classList={toggle(){}};
  click(){
    if(this.disabled || this.hidden) return;
    if(this.tag==='a'){downloads.push(this.download);return}
    return this.onclick();
  }
}
const elements={};
for(const [tag,kind,id] of page.matchAll(/<([a-z0-9]+)[^>]*\bid="([^"]+)"[^>]*>/g)){
  const e=new Element(kind);e.hidden=tag.includes(' hidden');e.disabled=tag.includes(' disabled');elements[id]=e;
}
const get=id=>{assert.ok(elements[id],id);return elements[id]};
const document=Object.assign(new Target(),{
  body:new Element('body'),hidden:false,hasFocus:()=>true,
  getElementById:get,createElement:kind=>new Element(kind)
});
const window=Object.assign(new Target(),{scrollTo(){}});
const context=vm.createContext({
  document,window,performance:{now:()=>now},Blob,
  Image:class extends Element {
    async decode(){assert.match(this.src,/^data:image\/png;base64,iVBOR/);decoded++}
  },
  URL:{createObjectURL(blob){captured.push(blob);return 'blob:offline'},revokeObjectURL(){}},
  setInterval(){},setTimeout(fn){fn()}
});
const run=code=>vm.runInContext(code,context);
const settle=()=>new Promise(resolve=>setImmediate(resolve));
const click=id=>get(id).click();
const mode=expected=>assert.equal(run('mode'),expected);
function verifyPause(fn){
  const before=run('elapsed()');fn();now+=5000;
  mode('paused');assert.ok(get('work').hidden);assert.equal(run('elapsed()'),before);
}
async function checkExport(n){
  assert.equal(downloads.at(-1),'reef-review-v5-'+n+'.csv');
  const lines=(await captured.at(-1).text()).trim().split('\r\n');
  assert.equal(lines.shift(),'item,position,views,active_seconds,pauses,response');
  assert.equal(lines.length,n);
  lines.forEach((line,i)=>{
    const [id,pos,count,sec,pauses,choice]=line.split(',');
    assert.equal(id,deck[i][0]);assert.equal(+pos,i+1);assert.equal(+count,deck[i][1].length);
    assert.equal(+sec,0.75);assert.equal(+pauses,i===0?3:i===1?1:0);
    assert.equal(choice,get('choices').children[i%11].textContent);
  });
}
(async()=>{
  run(script);mode('welcome');assert.ok(get('export').disabled);click('start');await settle();
  assert.equal(get('choices').children.length,11);
  for(let i=0;i<57;i++){
    mode('active');assert.ok(get('save').disabled);assert.equal(get('views').children.length,deck[i][1].length);
    click('save');assert.equal(run('records.length'),i);
    now+=250;
    if(i===0){
      verifyPause(()=>click('pause'));click('resume');
      verifyPause(()=>window.emit('blur'));click('resume');
      verifyPause(()=>{document.hidden=true;document.emit('visibilitychange')});
      click('resume');mode('paused');document.hidden=false;document.emit('visibilitychange');mode('paused');click('resume');
    }
    get('choices').children[i%11].click();assert.ok(!get('save').disabled);
    if(i===1){
      verifyPause(()=>click('export'));await checkExport(1);click('resume');
      assert.equal(get('choices').children[1]['aria-pressed'],'true');
    }
    now+=500;click('save');await settle();
  }
  mode('done');assert.equal(decoded,159);assert.equal(get('bar').value,57);
  click('export');await checkExport(57);
  assert.equal(downloads.length,2);
  console.log('Synthetic DOM passed. All 57 decisions, 159 mock decodes, 11 responses, manual/blur/hidden/export pauses, 0.750 s per item and 1/57 CSV rows. No file downloads.');
})().catch(e=>{console.error(e);process.exitCode=1});

/* 엔트리 보조 채점 — 규칙 기반(인공지능 사용 안 함) */
(function(){
const G=window.EGRADE={};
const NAMES={repeat_basic:'~번 반복하기',repeat_inf:'계속 반복하기',repeat_while_true:'~이 될 때까지(인 동안) 반복하기',_if:'만일 ~이라면',if_else:'만일 ~이라면 / 아니면',
 ask_and_wait:'묻고 대답 기다리기',get_canvas_input_value:'대답',set_variable:'변수를 ~로 정하기',change_variable:'변수에 ~만큼 더하기',get_variable:'변수 값',
 add_value_to_list:'리스트에 항목 추가하기',remove_value_from_list:'리스트 항목 삭제하기',change_value_list_index:'리스트 항목 바꾸기',insert_value_to_list:'리스트에 항목 넣기',value_of_index_from_list:'리스트의 ~번째 항목',length_of_list:'리스트 항목 수',
 function_create:'함수 만들기',func:'만든 함수 사용하기',create_clone:'복제본 만들기',when_clone_start:'복제본이 처음 생성되었을 때',delete_clone:'이 복제본 삭제하기',
 message_cast:'신호 보내기',message_cast_wait:'신호 보내고 기다리기',when_message_cast:'신호를 받았을 때',start_scene:'장면 시작하기',start_neighbor_scene:'다음 장면 시작하기',when_scene_start:'장면이 시작되었을 때',
 calc_rand:'무작위 수',start_drawing:'그리기 시작하기',brush_erase_all:'모든 붓 지우기',combine_something:'~과 ~를 합치기',quotient_and_mod:'몫/나머지',boolean_and_or:'그리고/또는',boolean_basic_operator:'비교(=, >, < 등)',
 calc_basic:'사칙 연산',dialog:'말하기',dialog_time:'~초 동안 말하기',text_append:'글 쓰기(뒤에 덧붙이기)',text_write:'글 쓰기',text_flush:'글 지우기',
 when_object_click:'오브젝트를 클릭했을 때',when_run_button_click:'시작하기 버튼을 클릭했을 때',move_direction:'이동 방향으로 움직이기',rotate_relative:'방향 회전하기',change_to_some_shape:'모양 바꾸기',wait_second:'~초 기다리기',stop_object:'코드 멈추기',locate_xy:'위치로 이동하기'};
const SKIP=new Set(['text','number','get_pictures','get_sounds','angle','True','False','function_field_label','function_field_string','function_field_boolean','function_general','get_canvas_input_value','get_variable']);
const key_=t=>/^func_/.test(t)?'func':/^stringParam_|^booleanParam_/.test(t)?null:t;

function walk(x,out){if(Array.isArray(x))x.forEach(v=>walk(v,out));else if(x&&typeof x==='object'){if(typeof x.type==='string')out.push(x.type);for(const k in x)if(k==='params'||k==='statements')walk(x[k],out)}}
function norm(b){if(b&&typeof b==='object'&&!Array.isArray(b))return [b.type,(b.params||[]).filter(p=>p!=null).map(norm),(b.statements||[]).map(st=>(st||[]).map(norm))];return b}
G.norm=norm;
function threadsOf(pj){const out=[];for(const o of pj.objects||[]){const sc=typeof o.script==='string'?JSON.parse(o.script):o.script;for(const th of sc||[])if(th&&th.length)out.push({obj:o.name,sig:JSON.stringify(th.map(norm))})}for(const f of pj.functions||[]){const sc=typeof f.content==='string'?JSON.parse(f.content):f.content;out.push({obj:'함수',sig:JSON.stringify((sc||[]).flat().map(norm))})}return out}
G.threadsOf=threadsOf;
function typesOf(pj){const t=[];for(const o of pj.objects||[])walk(typeof o.script==='string'?JSON.parse(o.script):o.script,t);for(const f of pj.functions||[])walk(typeof f.content==='string'?JSON.parse(f.content):f.content,t);return new Set(t.map(key_).filter(x=>x&&!SKIP.has(x)))}
G.typesOf=typesOf;

/* 활동별 채점 시나리오. steps: run | stop | ['wait',ms] | ['click','오브젝트 이름'] */
G.SPEC={
 p117:{steps:['run',['wait',1500]],dialogs:1},
 p118:{steps:['run',['wait',1800]],answers:['홍길동','15'],vars:['이름','나이'],dialogs:1},
 p122:{steps:[['click','추가하기 버튼'],['wait',900]],answers:['세계 여행'],lists:['나의 버킷 리스트']},
 p123:{steps:['run',['wait',600],['click','추가하기 버튼'],['wait',900]],answers:['하늘색 반티'],lists:['반티 리스트']},
 p126:{steps:['run',['wait',900],'stop','run',['wait',900],'stop','run',['wait',900],'stop','run',['wait',900]],answers:['25','60','120','200'],dialogs:1},
 p127:{},p129:{},p130:{},p133:{},p136:{},p138:{},p141:{},p141_2:{},
 p131:{steps:['run',['wait',6500]],vars:['단','곱하는 수'],texts:1},
 p132:{steps:['run',['wait',4500]],vars:['합'],dialogs:1},
 p140:{steps:['run',['wait',2500]],dialogs:1},
 p142:{steps:['run',['wait',1500],'stop','run',['wait',1500]],answers:['60','40'],dialogs:1,noBlocks:1},
 p145:{match:1,noBlocks:1}
};
G.spec=k=>G.SPEC[k.replace('-','_')];

const sleep=ms=>new Promise(r=>setTimeout(r,ms));
function objByName(n){return Entry.container.getAllObjects().find(o=>o.name===n)}
function snapshot(log){
 const vars={},lists={},texts={};
 for(const v of Entry.variableContainer.variables_)vars[v.name_]=String(v.value_);
 for(const l of Entry.variableContainer.lists_)lists[l.name_]=(l.array_||[]).map(a=>String(a.data));
 for(const o of Entry.container.getAllObjects())if(o.objectType==='textBox')texts[o.name]=String(o.entity.getText?o.entity.getText():'');
 return {vars,lists,texts,dialogs:log.slice()};
}
/* 학생 작품을 정해진 입력으로 실행해 결과를 모은다. 기다림은 20배 빠르게 */
G.runScenario=async function(spec,onStep){
 const log=[],answers=(spec.answers||[]).slice();
 const D=Entry.Dialog;function LD(a,b,c,d){const t=String(b==null?'':b).trim();if(c!=='ask'&&t&&log[log.length-1]!==t)log.push(t);return new D(a,b,c,d)}LD.prototype=D.prototype;Entry.Dialog=LD;
 const tw=Entry.TimeWaitManager,twAdd=tw.add,est=Entry.engine.setTimeout;
 tw.add=function(id,cb,ms){return twAdd.call(this,id,cb,ms/20)};
 Entry.engine.setTimeout=function(cb,ms){return est.call(this,cb,ms/20)};
 const iv=setInterval(()=>{const f=Entry.stage.inputField,c=Entry.container;if(f&&!f._isHidden&&c.inputValue&&c.inputValue.complete===false){c.setInputValue(answers.length?answers.shift():'1')}},60);
 let snap;
 try{
  if(Entry.engine.state!=='stop'){Entry.engine.toggleStop();await sleep(300)}
  for(const s of spec.steps){
   if(onStep)onStep();
   if(s==='run'){Entry.engine.toggleRun();await sleep(300)}
   else if(s==='stop'){snap=snapshot(log);Entry.engine.toggleStop();await sleep(300)}
   else if(s[0]==='wait')await sleep(s[1]);
   else if(s[0]==='click'){const o=objByName(s[1]);if(!o)throw new Error('“'+s[1]+'” 오브젝트를 찾지 못했어요. 오브젝트 이름을 바꾸지 않았는지 확인해 주세요.');if(Entry.engine.state==='stop'){Entry.engine.toggleRun();await sleep(300)}Entry.dispatchEvent('entityClick',o.entity);await sleep(200)}
  }
  snap=snapshot(log);
 }finally{clearInterval(iv);Entry.Dialog=D;tw.add=twAdd;Entry.engine.setTimeout=est;if(Entry.engine.state!=='stop')Entry.engine.toggleStop()}
 return snap;
};

/* 결과 비교. 반환: [{ok,title,detail}] */
G.compare=function(k,spec,got,exp,pj,refTypes,refThreads){
 const R=[];
 if(spec.match&&refThreads){
  const mine=new Set(threadsOf(pj).map(t=>t.sig));const miss=refThreads.filter(t=>!mine.has(t.sig));
  const objs=[...new Set(miss.map(t=>t.obj))];
  R.push({ok:!miss.length,title:'오류 수정',detail:miss.length?'아직 고쳐지지 않은 코드가 '+miss.length+'곳 있어요: '+objs.join(', ')+'. 교과서의 오류 사항을 다시 읽고 해당 코드를 살펴보세요.':'교과서에서 찾으라는 오류를 모두 고쳤어요.'});
 }
 if(exp&&got){
  for(const v of spec.vars||[]){const e=exp.vars[v],g=got.vars[v];R.push({ok:g!==undefined&&String(g)===String(e),title:'변수 「'+v+'」 값',detail:g===undefined?'「'+v+'」 변수가 없어요. 변수 이름을 바꾸거나 지우지 않았는지 확인하세요.':'기대한 값 '+e+' / 내 결과 '+g}) }
  for(const l of spec.lists||[]){const e=exp.lists[l]||[],g=got.lists[l];R.push({ok:!!g&&JSON.stringify(g)===JSON.stringify(e),title:'리스트 「'+l+'」 내용',detail:!g?'「'+l+'」 리스트가 없어요.':'기대한 내용 ['+e.join(', ')+'] / 내 결과 ['+g.join(', ')+']'})}
  if(spec.texts){for(const n in exp.texts){if(!exp.texts[n])continue;const g=got.texts[n];R.push({ok:g===exp.texts[n],title:'글상자 「'+n+'」',detail:'기대한 글 「'+exp.texts[n]+'」 / 내 결과 「'+(g||'')+'」'})}}
  if(spec.dialogs){const said=got.dialogs;const hit=t=>{const nums=t.match(/-?\d+(\.\d+)?/g);return nums?said.some(d=>nums.every(n=>d.includes(n))):said.some(d=>d.includes(t.trim()))};const miss=exp.dialogs.filter(t=>!hit(t));
   R.push({ok:!miss.length,title:'말하기 결과',detail:miss.length?'정해진 입력('+((spec.answers||[]).join(', ')||'없음')+')으로 실행했을 때 이 말이 나오지 않았어요: 「'+miss.slice(0,3).join('」, 「')+'」'+(miss.length>3?' 외 '+(miss.length-3)+'개':''):'기대한 말을 모두 했어요.'})}
 }
 if(!spec.noBlocks&&refTypes){
  const mine=typesOf(pj);const need=[...refTypes].filter(t=>!mine.has(t)&&NAMES[t]&&!/^when_run_button_click$/.test(t));
  R.push({ok:!need.length,title:'사용한 블록',detail:need.length?'교과서 작품에 쓰인 블록 중 아직 쓰지 않은 것: '+need.map(t=>NAMES[t]).join(', ')+'. 다른 방법으로 해결했다면 괜찮아요.':'교과서 작품에 쓰인 핵심 블록을 모두 사용했어요.'});
 }
 return R;
};
})();

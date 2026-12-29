'use strict';
const $=id=>document.getElementById(id);
const offline=Boolean(window.STUDIO_OFFLINE);
const names=['用户反馈','准备数据','模型训练','对比评测','版本发布','推理服务','实验记录','后续课题','强化学习'];
const captions=['先验证问题','构造学习材料','让模型学新要求','决定能否上线','发布到本机','重新发起请求'];
const titles=['为什么推荐了 180 米外的店？','准备能教会模型的例子','训练一个候选版本','新版真的更好吗？','把通过验收的版本投入使用','看看用户现在会收到什么','这个模型是怎么来的？','一次迭代之后，还会遇到什么？','亲手做一轮强化学习'];
const intros=['你负责门店助手。用户要求步行不超过 80 米，助手却推荐了更远的店。先用同样的请求检查 V1。','保留旧版已经会做的题，同时补上新的距离要求。训练时只给示范，验收题单独保存。','从 V1 继续训练。选一个训练预算，观察模型怎样从示范中学习。此时用户仍在使用 V1。','同一份题目，分别交给旧版和候选版。先看有没有修好原问题，再看新能力和旧能力。','确认评测的权重与准备发布的权重完全一致。切换前会用独立进程加载候选版本，复测原始请求。','改一处距离，或者取消上限。查看当前版本真实生成的答案，再试着回滚。','每个实验都有独立的数据、权重、评测和本机服务版本。切换实验会切换这套工作环境。','每次只加一个工程问题。先把一项需求从反馈走到发布，再研究故障和资源调度。','用 GRPO 让模型比较自己的多次尝试。你来出题、检查奖励、更新 LoRA，再看它对同一道题的回答有没有变化。'];
let mine=null,ref=null,mode=offline?'reference':'live',page=0,choice='normal',sample=0,filter='improved',idx=0,meters=180,limited=true,notice='',pending=false,polling=false;
function html(x){return String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')}
function icon(key){const lines={logo:'<path d="M5 7l7-4 7 4v8l-7 5-7-5zM5 7l7 5 7-5m-7 5v8"/>',log:'<path d="M5 3h14v18H5zM9 8h6M9 12h6M9 16h3"/>',learn:'<path d="M12 6C8 3 6 3 2 4v14c4-1 6-1 10 2 4-3 6-3 10-2V4c-4-1-6-1-10 2v14"/>',next:'<path d="M5 12h14m-6-6 6 6-6 6"/>',check:'<path d="M5 12l5 5L20 7"/>'};return `<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">${lines[key]}</svg>`}
function data(){return mode==='live'?mine:ref}
function btn(label,action,style='primary wide',disabled=false){return `<button class="${style}" data-do="${action}" ${disabled?'disabled':''}>${label}</button>`}
function next(label,p){return btn(label+icon('next'),'page-'+p)}
function chip(t,a=''){return `<span class="cap ${a}">${t}</span>`}
function fact(k,v){return `<div class="bar fact"><span>${k}</span><b>${v}</b></div>`}
function tip(t,style=''){return `<div class="tip ${style}">${t}</div>`}
function metrics(values){return '<div class="metrics">'+values.map(([k,v])=>`<div><small>${k}</small><strong>${v}</strong></div>`).join('')+'</div>'}
function block(t){return '<div class="card">'+t+'</div>'}
function pre(t){return '<pre>'+html(t)+'</pre>'}
function note(label,text){return `<details><summary>${label}</summary>${text}</details>`}
function format(x){return x==='N'?'没有合适的店':x==='A'?'A · 白湾':x==='B'?'B · 南路':x==='C'?'C · 山苑':'格式不符'}
function time(t){return t.slice(11,19)}
function option(v,label,c){return `<option value="${v}" ${c===v?'selected':''}>${html(label)}</option>`}
function big(a,b){return `<div class="bar"><h2>${a}</h2>${b||''}</div>`}
function modeLive(){return mode==='live'}
function split(main,actions,more=''){return `<div class="grid"><div class="stack">${main}</div><div class="stack"><section class="card action">${actions}</section>${more}</div></div>`}
function act(h,desc,buttons){return `<h2>${h}</h2><p>${desc}</p>${buttons}`}
function result(o){return `<div class="outcome ${o.prediction===o.gold?'':'bad'}"><b>${format(o.prediction)}</b>　<code>${html(o.raw)}</code><br>规则答案　${format(o.gold)} · ${o.prediction===o.gold?'符合要求':'不符合要求'}</div>`}
function drawMap(){
 return `<svg class="map" viewBox="0 0 560 220" role="img" aria-label="距离示意。用户希望在 80 米内找到门店，B 距离 180 米，A 230 米，C 340 米，三家都在范围外。">
 <defs>
 <pattern id="blocks" width="98" height="66" patternUnits="userSpaceOnUse" patternTransform="rotate(-12)">
 <rect width="98" height="66" fill="#fafbf8"/><rect x="3" y="3" width="91" height="59" rx="7" fill="#e5ebe8"/>
 <path d="M15 31h60M52 10v41" stroke="#dae3df" fill="none" stroke-width="10"/>
 </pattern></defs>
 <rect width="560" height="220" fill="url(#blocks)"/>
 <path d="M295 -20Q356 90 361 144T414 258" stroke="#c3dfe8" fill="none" stroke-width="31"/>
 <path d="M-12 163L245 109 337 103 567 51M185 -20L228 243M432 -30L483 236" stroke="white" stroke-width="14" fill="none"/>
 <path d="M-18 25L76 4Q90 2 92 10L107 66 0 92Z M455 176L552 156 572 161 570 238 467 240Z" fill="#c8e6d5"/>
 <circle cx="145" cy="130" r="69" fill="#50bd9e" fill-opacity=".16" stroke="#0a9176" stroke-width="1.6" stroke-dasharray="5 4"/>
 <path d="M145 130L245 109 337 103 390 91" stroke="#cc813c" stroke-width="3" stroke-linecap="round" stroke-dasharray="6 6" fill="none"/>
 <g font-size="13" fill="#294c50" text-anchor="middle" font-weight="600">
 <circle cx="145" cy="130" r="10" fill="#14665c" stroke="white" stroke-width="3"/><text x="145" y="113" fill="#065347">你的位置</text>
 <rect x="98" y="156" rx="12" width="94" height="24" fill="#edfdf6"/><text x="145" y="172" fill="#166557">80 米范围</text>
 ${[[258,68,'A','230','#557483'],[390,96,'B','180','#b95324'],[492,173,'C','340','#74828b']].map(([x,y,t,d,c])=>`<g transform="translate(${x} ${y})"><path d="M0 0C-3-6-16-13-16-24a16 16 0 1 1 32 0C16-13 4-6 0 0Z" fill="${c}" stroke="white" stroke-width="2"/><text x="0" y="-19" fill="white">${t}</text><rect x="-31" y="4" width="62" height="24" rx="9" fill="white"/><text x="0" y="20" fill="${c}">${d} 米</text></g>`).join('')}
 </g></svg>`}
function issue(s){
 const done=s.incident;
 const stores=[['A','白湾','营业 · 有儿童椅',230],['B','南路','营业 · 有儿童椅',180],['C','山苑','休息 · 无儿童椅',340]];
 let card=block(big('用户反馈',chip('门店助手 · 001'))+'<div class="quote">“带着孩子走不远，能帮我找一家 80 米内、正在营业且有儿童椅的店吗？”</div>'+drawMap()+stores.map(([id,name,info,d])=>`<div class="store ${id==='B'?'selected':''}"><span class="pill">${id}</span><b>${name}</b><span class="quiet">${info}</span><span>${d} 米</span></div>`).join('')+'<small>教学用合成场景，示意图不按比例。</small>');
 let a=done?act('V1 的实际回答','在这条请求中，没有店铺满足全部条件。',result(done.output)+next('下一步，准备数据',1)+note('查看传给模型的完整输入',pre(done.prompt))):act('第一步，复现反馈','调用旧版门店助手，看它会选择哪家店。你可以先想一想，应该选 B 还是回答没有合适的店？',btn('调用 V1 复现问题'+icon('next'),'reproduce')+'<div class="act-foot">在本机执行一次真实推理</div>');
 return split(card,a,block('<h3>这次要交付什么？</h3><div class="ticks"><div class="tick"><b>1</b>让助手遵守 80 米的步行上限。</div><div class="tick"><b>2</b>没提上限时，仍会推荐最近的店。</div><div class="tick"><b>3</b>验收通过后上线，出问题可以退回。</div></div>')+tip('你的角色是这次模型更新的负责人。平台帮你保存数据、训练记录、候选版本和发布历史。','note'))
}
function prepare(s){
 const d=s.data;
 const ex=d?.examples[sample];
 const top=block(big('一个数据集，三种用途',chip(d?'已生成':'待生成',d?'good':''))+metrics([['训练示范',d?.counts.train??768],['80 米验收',d?.counts.new??48],['旧任务验收',d?.counts.old??24]])+'<p class="quiet">合成商店、营业状态和服务条件。训练集里既有能推荐的，也有需要拒绝的。验收集不参与参数更新，用户的原题单独保留。</p>');
 const card=d?block(big('检查训练示范',chip((sample+1)+' / '+d.examples.length))+'<div class="block cluster">'+['超出上限','正好 80 米','范围内','未提上限'].map((v,i)=>btn(v,'example-'+i,i===sample?'primary sm':'sm')).join('')+'</div>'+pre(ex.prompt)+fact('示范答案',html(ex.gold))+'<small>N 表示没有满足条件的门店。其余字母对应题面里的门店编号。</small>'):tip('如果只提供超出范围的例子，模型可能学成“每次都说没有”。还要给它 80 米以内、恰好 80 米和不设上限的示范。');
 return split(top+card,d?act('训练材料已就绪','看过几条标准答案后，决定给模型多少次学习机会。',next('配置训练任务',2)+note('数据版本',pre(d.digest))):act('生成训练数据','平台按预设规则构造示范，剔除与既有任务重合的场景，并固定验收题。',btn('生成并检查数据','prepare')),tip('你负责定义什么是正确答案。平台负责把这份定义变成可复现的数据集。','note'))
}
function curve(losses){
 const max=Math.max(...losses,.001);
 const pts=losses.map((v,i)=>(10+i*480/(losses.length-1))+','+(136-120*v/max)).join(' ');
 return `<svg class="chart" viewBox="0 0 500 163" role="img" aria-label="训练损失曲线"><g stroke="#dce6e2" stroke-width="1"><path d="M10 16H490M10 56H490M10 96H490M10 136H490"/></g><polygon points="10,136 ${pts} 490,136" fill="#b9eadc" opacity=".36"/><polyline fill="none" stroke="#058577" stroke-width="2.3" points="${pts}"/><g font-size="12" fill="#586e79"><text x="10" y="155">第 1 步</text><text x="490" y="155" text-anchor="end">第 ${losses.length} 步</text></g></svg>`
}
function train(s){
 const t=s.trained,p=s.progress,working=s.job?.action==='train',budget=s.budget||choice;
 const choices=[['normal','标准训练 · 96 步','使用全部 768 条示范，第一次推荐。'],['short','短训练 · 8 步','只使用前 64 条示范，观察预算不足时的结果。']];
 const card=block(big('训练任务',chip('监督微调 · SFT'))+fact('初始版本','门店助手 V1')+fact('基础模型','Qwen3-0.6B-Base')+fact('训练方式','LoRA · 每批 8 条')+fact('计算资源','Apple GPU · 本机')+'<div class="budgets">'+choices.filter(([k])=>!s.budget||k===budget).map(([k,h,c])=>btn('<b>'+h+'</b><small>'+c+'</small>','budget-'+k,budget===k?'on':'',!!s.budget)).join('')+'</div>');
 let stats=t?block(big('模型已经完成更新',chip(t.steps+' 步','good'))+metrics([['初始损失',t.first_loss.toFixed(3)],['末步损失',t.last_loss.toFixed(3)],['训练时长',Math.round(t.train_seconds)+' 秒']])+curve(t.losses)+fact('可训练参数',t.trainable.toLocaleString())+fact('MLX 峰值内存',t.peak_gb.toFixed(2)+' GB')+fact('最后一次从第几步恢复',t.resumed_from||'连续训练')):'';
 let a=t?act('候选版本已生成','训练损失描述模型在这些示范上学得怎么样。下一步用没见过的题测试。',next('去做对比评测',3)):working?act('正在训练候选版','每 8 步保存一次权重、优化器状态和进度。',p?.step?'<div class="bar"><b>第 '+p.step+' / '+p.total+' 步</b><small>损失 '+p.loss.toFixed(4)+'</small></div><div class="progress"><i style="width:'+100*p.step/p.total+'%"></i></div>':'<p class="poll">启动训练进程…</p>'):act(s.paused?'已暂停在第 '+s.paused.step+' 步':'提交给本机训练进程',s.paused?'已保存检查点，可以关闭页面，之后继续这次训练。':'只更新少量增量参数。训练不会替换当前服务的 V1。',btn(s.paused?'从检查点继续训练':'提交训练任务','train')+'<div class="act-foot">'+(budget==='normal'?'通常约 1–2 分钟，可以暂停':'通常约 10–20 秒')+'</div>');
 if(working&&budget==='normal')a+=btn(s.job.pause_requested?'将在下一个检查点暂停':'下个检查点暂停','pause','wide',s.job.pause_requested);
 return split(card+stats,a,tip('试一试训练中断。标准训练开始后点暂停，等到检查点保存完成，再继续训练。观察进度从哪里开始。','note'))
}

const rates=[['new','有 80 米上限'],['positive','　有合适的店'],['none','　没有合适的店'],['old','无上限旧题']];
function checks(e){
 return '<div class="ticks">'+e.checks.map(([k,ok])=>'<div class="tick"><b class="'+(ok?'ok':'danger')+'">'+(ok?'✓':'×')+'</b>'+html(k)+'</div>').join('')+'</div>'
}
function scores(e){
 return '<table class="block"><tr><th>同一组题</th><th>V1</th><th>候选 V2</th><th>变化</th></tr>'+rates.map(([k,t])=>{let r=e.summary[k],v=r.after-r.before;return `<tr><td>${t}</td><td>${r.before}/${r.n}</td><td><b>${r.after}/${r.n}</b></td><td class="${v>0?'ok':v<0?'danger':'quiet'}">${v>0?'+':''}${v}</td></tr>`}).join('')+'</table>'
}
function compare(s){
 const e=s.evaluation;
 if(!e)return split(block(big('发布前的四项检查')+checks({checks:[['原来的 180 米推荐问题得到修复。',true],['80 米新题至少答对 70%，并超过 V1。',true],['有合适门店和没有合适门店各答对至少 60%。',true],['原任务至少答对 85%，下降不超过 8 个百分点。',true]]}).replaceAll('✓','·')+'<p class="quiet block">以上是本次教学实验预先约定的条件。即使平均分提高，其他条件不通过也会拦截发布。</p>'),act('开始验收','两版模型现场回答 72 道题，并重新检查最初那条用户反馈。',btn('运行对比评测','evaluate')+'<small>本机通常需要约 10–25 秒</small>'));
 let kinds={improved:['从错到对',r=>r.before!==r.gold&&r.after===r.gold],broken:['从对到错',r=>r.before===r.gold&&r.after!==r.gold],edge:['恰好 80 米',r=>r.kind==='edge'],miss:['新版仍错',r=>r.after!==r.gold],old:['旧能力',r=>r.split==='old'],all:['全部',()=>true]};
 const rows=e.rows.filter(kinds[filter][1]),r=rows[idx%rows.length];
 const left=block(big('新旧版本正确数',chip('固定验收题'))+scores(e)+'<small>中间两行是新题的细分，避免一律回答“没有”也能拿高分。</small>')+block(big('逐题检查',btn('下一题 →','nextCase','sm',rows.length<2))+'<div class="block"><select id="filter" aria-label="选择评测切片">'+Object.keys(kinds).map(k=>option(k,kinds[k][0]+' · '+e.rows.filter(kinds[k][1]).length+' 题',filter)).join('')+'</select></div>'+(r?pre(r.uid+'   '+(1+idx%rows.length)+' / '+rows.length+'\n'+r.prompt)+metrics([['正确答案',r.gold],['V1',r.before||'异常'],['V2',r.after||'异常']])+note('对照原文',pre('V1  '+r.before_raw+'\nV2  '+r.after_raw)):'<p>这组没有题目。</p>'));
 const status=e.passed?'达到发布条件':'发布已拦截';
 const right=big(status,chip(e.passed?'可发布':'未通过',e.passed?'good':'bad'))+checks(e)+'<small>V2 对原始反馈的答案</small>'+result(e.incident)+(e.passed?next('检查发布版本',4):act('继续排查','先看从对变错的题，再另开一次标准训练。原实验记录会保留。',modeLive()?btn('另开实验','new'):btn('看标准训练结果','standard')))+btn('复查从对变错的题','broken','wide');
 return split(left,right,tip('本次只覆盖固定 80 米、按 10 米递增的合成场景。验收通过仍会有错题，不能推断其他距离和真实用户请求。','note'))
}
function version(s){
 let r=s.trained,e=s.evaluation;
 let left=block(big('门店助手 · V2',chip(s.published?'已经发布':'待发布'))+fact('基于','Qwen3-0.6B-Base + V1 增量')+fact('训练数据',s.data.digest.slice(0,13)+'…')+fact('LoRA 权重',r.files['adapters.safetensors'].slice(0,13)+'…')+fact('训练进度',r.steps+' 步')+fact('当前服务',s.live)+note('查看完整版本信息',pre(JSON.stringify({run:s.id,base:s.base,source:s.source,weights:r.files},null,2))))+block(big('本次验收')+checks(e));
 let actn=s.published?act('已有可回滚的版本','上线后再发一次请求。切换版本时要验证用户真正收到的答案。',next('进入推理服务',5)):act('现在发布吗？','发布会在本机复制已验收的增量权重，并重新加载检查。确认修复后才接收后续请求。',btn('发布 V2 到本机','deploy')+btn('暂缓，先看错题','broken','wide'));
 return split(left,actn,tip('这里的发布范围仅限当前实验的本机接口。不会上传权重，也不会更改以前的训练实验。','note'))
}
function callDetails(r){
 return `<div class="row"><small>${r.version} · 南路 ${r.world.shops[1].m} 米 · ${r.world.radius?'有 80 米上限':'不限距离'}</small></div>${result(r.output)}${note('完整输入和原始输出',pre(r.prompt+'\n'+r.output.raw))}`
}
function service(s){
 let live=modeLive(),last=s.calls[0],ready=s.live==='V2',kind=ready?'rollback':'restore';
 const controls=live?`<div class="field block"><label for="distance">南路门店 B 的距离</label><select id="distance">${Array.from({length:30},(_,i)=>10*(i+1)).filter(m=>m!==230).map(m=>option(m,m+' 米',meters)).join('')}</select><label><input id="rule" type="checkbox" ${limited?'checked':''}> 要求步行不超过 80 米</label></div><div class="block">${btn('调用当前模型','predict')}</div>`:'<p class="quiet">下方记录是发布后真实调用的结果。选择任意一条回放。</p>';
 const ordered=live?s.calls:s.calls.slice().reverse();
 const pick=live?last:ordered[Math.min(idx,ordered.length-1)];
 const card=block(big('测试门店助手',chip(live?s.live+' 本机运行':'实测回放','good'))+controls+(pick?'<div class="block"><small>'+(live?'上一次已完成的请求':'历史请求')+'</small>'+callDetails(pick)+'</div>':'')+(live?note('开发接口 · 本机直接调用',pre("curl -s "+location.origin+"/api/predict -H 'Content-Type: application/json' -d '"+JSON.stringify({meters,limited})+"'")):''));
 const logs=block(big('请求记录',chip(ordered.length+' 条'))+'<table><tr><th>时间</th><th>版本</th><th>B 距离</th><th>上限</th><th>回答</th></tr>'+ordered.map((r,j)=>`<tr><td>${live?time(r.when):btn(time(r.when),'read-'+j,'sm')}</td><td>${r.version}</td><td>${r.world.shops[1].m} 米</td><td>${r.world.radius?'80 米':'无'}</td><td>${html(r.output.prediction||'异常')}</td></tr>`).join('')+'</table>');
 const buttons=live?btn(ready?'回滚到 V1':'重新启用 V2',kind,'wide')+btn('查看实验记录','page-6','wide'):next('看看后续课题',7);
 const right=act('完成一次服务验证','先把 B 设为 80 米，再改成 90 米。最后取消上限，观察回答。回滚会自动用原题检查 V1。',buttons)+s.history.slice().reverse().map(h=>fact(time(h.when)+' · '+({deploy:'发布',restore:'恢复',rollback:'回滚'}[h.action]),h.version+' → '+h.smoke.prediction)).join('');
 return split(card+logs,right,tip('为方便看清版本变化，每次请求都独立加载权重。服务一次只处理一个任务，耗时含加载时间。','note'))
}
function records(s){
 return split(block(big('事件记录',chip(s.id))+'<div class="ticks">'+s.events.slice().reverse().map(r=>`<div class="fact"><div class="bar"><span>${time(r.time)} · ${({start:'开始',done:'完成',error:'失败',new:'新建'}[r.kind])}</span><b>${html(r.label)}</b></div><small>${r.job||''} ${r.seconds!=null?' · '+r.seconds+' 秒':''} ${r.version||''}</small></div>`).join('')+'</div>'),modeLive()?act('切换本机实验','训练和发布历史相互独立。切换后，推理接口会使用所选实验的当前版本。','<select id="runId" aria-label="选择实验">'+s.experiments.map(x=>option(x.id,x.created.slice(5,16).replace('T',' ')+' · '+(x.budget==='normal'?'标准':x.budget==='short'?'短训练':'准备中')+' · '+x.live,s.id)).join('')+'</select>'+btn('另开一次实验','new')+next('回到当前进度',s.phase)):act('回放模式','这些是已经完成的实测记录。不会修改你的版本。',next('回到用户反馈',0)),tip('每次操作单独保存任务编号。平台只会把当前任务的结果更新到对应的实验。','note'))
}
function further(){
 let a=offline?'../llm-lab/从零到发布.html':'/lab.html',b=offline?'../work/rollout-lab/一条回答如何改变训练.html':'/rollout.html';
 if(!resources.lab)a=null;if(!resources.rollout)b=null;
 let items=[
 ['01','模型是从哪里来的？','从随机参数训练小模型，再从 Qwen 基模继续训练。跟着数据看预训练、微调、偏好训练和强化学习怎样改变权重。','打开已有训练实验',a],
 ['02','错误接收一份回答，为什么会影响训练？','从真实的 GRPO 采样看旧回答抢先到达，切换接收策略，观察训练参数和开发题怎样变化。','打开已有采样回放',b],
 ['03','训练到一半被抢占怎么办？','回到标准训练，点“下个检查点暂停”，再恢复，比较同一预算下的权重。下一步再引入多机分片和调度。','',null],
 ['04','一张卡要先训练，还是先回答用户？','后续设计。在固定算力下同时跑请求和训练任务，测用户等待、训练进度和旧样本比例。当前版本只提供单机串行执行。','',null]];
 return '<div class="stack">'+block(big('先用一组回答完成 GRPO 训练',chip('已上线','good'))+'<p>选一个 SFT 起点，观察模型怎样在门店选择中尝试、得分和调整参数。</p>'+next('进入强化学习',8))+items.filter(([i,t,x,label,url])=>url||!label).map(([i,t,x,label,url])=>block(big(i+'　'+t,chip(url?'已有实验':i==='03'?'当前可体验':'后续计划'))+'<p class="quiet">'+x+'</p>'+(url?'<a class="primary" target="_blank" rel="noopener" href="'+url+'">'+label+' ↗</a>':''))).join('')+'</div>'
}

let shortRef=null,standardRef=null,grpoRef=null,resources={lab:true,rollout:true};
function behind(n,s){
 const jobs=[
 ['推理服务','用户请求 + 当前模型','把问题和三家店的状态转成固定提示词。模型自由生成答案，独立的规则程序再判断对错。此时没有更新参数。','原始回答、实际版本和耗时','worker.py › infer · engine.py › predict'],
 ['数据管理','业务规则 + 合成的门店记录','生成 80 米以内、等于上限、超过上限和不限距离的例子。以门店条件核对场景重复，冻结训练题和验收题。','带版本摘要的数据清单','engine_data.py › prepare · data/manifest.json'],
 ['训练执行','V1 权重 + 一批 8 条示范','平台派发一个子进程给本机 GPU。MLX 计算示范答案的损失，AdamW 更新约 131 万个 LoRA 参数。每 8 步保存训练进度。','候选权重、优化器状态、损失记录','core.py › Studio.launch · engine.py › train'],
 ['评测系统','旧版、候选版和同一套独立题','固定解码方式，记录每条原始生成。用规则单独算答案，检查修复、拒绝、命中和旧能力。评测不会训练模型。','每道题的回答和发布判定','engine.py › evaluate · gate.py › assess'],
 ['模型版本管理','验收结果 + 对应的候选权重','核对文件摘要，将配置和增量权重写入独立发布目录。在另一个进程中加载，原题通过后才切换当前版本。','发布清单和可回滚的版本指针','worker.py › smoke · release/version.json'],
 ['推理与运维','当前版本 + 用户新请求','根据当前实验的版本选择对应权重，回答并记录输入、输出、版本和耗时。回滚只切换版本，不重新训练。','可回放的请求与切换记录','serve.py › /api/predict · core.py › active_path']
 ];
 if(n>=jobs.length)return '';
 const [part,input,work,output,where]=jobs[n];
 return '<div class="block">'+block('<details style="padding:0"><summary><b>平台在做什么？　'+part+'</b></summary><div class="block">'+fact('输入',input)+'<p>'+work+'</p>'+fact('产物',output)+pre(where)+'</div></details>')+'</div>'
}

function render(){
 let s=data(),live=modeLive(),busy=s.job,phase=s.phase;
 if(!s)return;
 if(phase===4&&!s.evaluation.passed)phase=3;
 if(page>phase&&page<6)page=phase;
 const nav=(n,i)=>{let locked=i<6&&i>phase,done=i<phase;
 return `<button data-do="page-${i}" class="${i===page?'active':''} ${done?'done':''}" ${locked?'disabled':''}>${i>5?icon(i===6?'log':i===8?'logo':'learn'):`<span class="index">${done?'✓':i+1}</span>`}${n}</button>`};
 const brand=`<aside><div class="brand"><div class="logo">${icon('logo')}</div><b>RL Train &amp; Serve<small>强化学习推训平台 · 1.2</small></b></div><div class="label">本次迭代</div><div class="nav stages">${names.slice(0,6).map(nav).join('')}</div><div class="nav subnav">${nav(names[8],8)}${nav(names[6],6)}${nav(names[7],7)}</div><div class="sidetip">本机教学环境<br>Qwen3 · MLX · Apple GPU</div></aside>`;
 const toggle=offline?'<small>仅回放实测记录</small>':!(standardRef?.evaluation&&shortRef?.evaluation&&grpoRef?.after)?'':`<div class="switch"><button aria-pressed="${live}" data-do="live">我来操作</button><button aria-pressed="${!live}" data-do="reference">实测回放</button></div>`;
 let top=`<header class="bar top"><div class="row"><b id="modeltag">门店助手</b><span class="tag ${busy?'busy':''}"><i></i>${live?(busy?'任务执行中':s.live+' · 本机服务'):'实测记录'}</span></div><div class="row">${toggle}${live?btn('＋ 另开实验','new','sm new',!!busy):''}</div></header>`;
 let caption=page<6?'任务 01　 /　门店助手的 80 米需求　 ·　'+(page+1)+' / 6':page===8?'任务 02　 /　门店助手的强化学习　 ·　GRPO':'RL Train &amp; Serve　/　'+names[page];
 const title=`<div class="intro"><div class="kicker">${caption}</div><h1>${titles[page]}</h1><p>${intros[page]}</p></div>`;
 let banner=live?'':`<div class="bar busyline">${chip('只读 · 不执行训练')}<div class="switch"><button aria-pressed="${ref===standardRef}" data-do="standard">96 步 · 完整迭代</button><button aria-pressed="${ref===shortRef}" data-do="short">8 步 · 拦截发布</button></div></div>`;
 if(page===8)banner='';
 if(live&&s.paused&&page!==2)banner+=tip('任务已暂停在第 '+s.paused.step+' 步。打开「模型训练」继续。');
 if(busy){banner+=`<div class="tip busyline bar" role="status"><span><span class="wheel"></span>　${busy.title} · 已用 ${Math.max(0,Math.floor(Date.now()/1000-busy.started))} 秒</span><span>${html(s.progress?.message||'本机任务进行中')}</span></div>`}
 if(notice||s.problem)banner+=`<div class="tip warn busyline" role="alert">${html(notice||s.problem)}　${btn('刷新','refresh','sm')}</div>`;
 const content=[issue,prepare,train,compare,version,service,records,further,RL.content][page](s);
 const foot=`<div class="bar foot"><span>${offline?(page===8?'这是回放。双击「打开强化学习.command」可以自己训练。':'本页使用本机实测数据。双击「打开推训平台.command」可以自己训练。'):live?'实验 '+s.id+' · 数据和权重留在本机':'回放不影响自己的实验。'}</span>${page>0&&page<6?btn('← 上一步','page-'+(page-1),'sm'):''}</div>`;
 $('desk').innerHTML=brand+'<div class="work">'+top+'<main>'+banner+title+content+behind(page,s)+foot+'</main></div>';
 if(busy)document.querySelectorAll('[data-do],select,input').forEach(el=>{let a=el.dataset.do||'';if(!a.startsWith('page')&&!a.startsWith('example')&&!['reference','pause','live','refresh'].includes(a))el.disabled=true});
 if(window.innerWidth<=880&&page<6){let bar=document.querySelector('.stages');let active=bar.querySelector('.active');bar.scrollLeft=Math.max(0,active.offsetLeft-bar.clientWidth/2+30)}
}
async function api(url,data){
 let r=await fetch(url,data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{}),x=await r.json();
 if(!r.ok)throw Error(x.error||'请重新打开本机页面');
 return x
}
function reset(target){page=target;
 if(!offline&&(target===8||['#grpo','#review'].includes(location.hash)))history.replaceState(null,'',location.pathname+(page===8?'#grpo':''));
 idx=0;sample=0;filter='improved';meters=180;limited=true;window.scrollTo({top:0});notice=''}
async function refresh(){
 let old=mine;
 mine=await api('/api/state');
 if(!modeLive())return;
 if(old&&old.id!==mine.id)reset(mine.phase);
 if(old?.job&&!mine.job&&!mine.problem){
   if(old.job.action==='rl_review'&&page===8)RL.openReport();
   if(old.job.action==='deploy'&&page===4)reset(5);
   if(['predict','rollback','restore'].includes(old.job.action)&&page===5){
     const w=mine.calls[0].world;meters=w.shops[1].m;limited=!!w.radius;
   }
 }
 render()
}
async function submit(a,extra={}){
 if(pending||!modeLive())return;
 pending=true;
 document.querySelectorAll('button,select,input').forEach(el=>el.disabled=true);
 try{
  notice='';
  mine=await api('/api/action',{action:a,run:mine.id,revision:mine.revision,...extra});
  if(a==='new'||a==='switch'){choice='normal';reset(page===8?8:mine.phase)}
  render();
 }catch(e){notice=e.message;await refresh()}finally{pending=false}
}
function failure(e){
 if(mine||ref){notice=e.message||'与本机服务断开，请检查终端';render()}
 else $('desk').innerHTML='<main><h2>无法打开工作台</h2><p>请从项目目录双击「打开推训平台.command」。</p><p>'+html(e.message)+'</p></main>'
}
async function click(a){
 if(a.startsWith('rl_')||a.startsWith('rl-'))return RL.handle(a);
 if(a.startsWith('page-')){reset(Number(a.slice(5)))}
 else if(a==='live'||a==='reference'){mode=a;ref=standardRef;reset(page===8?8:a==='live'?mine.phase:0);if(a==='live')await refresh()}
 else if(a==='standard'||a==='short'){ref=a==='short'?shortRef:standardRef;reset(Math.min(page,3))}
 else if(a==='refresh'){notice='';if(modeLive())await refresh()}
 else if(a==='broken'){reset(3);filter='broken';requestAnimationFrame(()=> $('filter')?.scrollIntoView({block:'center'}))}
 else if(a==='nextCase'){idx++}
 else if(a.startsWith('read-')){idx=Number(a.slice(5))}
 else if(a.startsWith('budget-'))choice=a.slice(7);
 else if(a.startsWith('example-'))sample=Number(a.slice(8));
 else return submit(a,a==='train'?{budget:mine.budget||choice}:a==='predict'?{meters,limited}:{});
 render()
}
$('desk').addEventListener('click',e=>{let el=e.target.closest('button[data-do]');if(el&&!el.disabled)click(el.dataset.do).catch(failure)});
$('desk').addEventListener('input',e=>RL.input(e.target));
$('desk').addEventListener('change',e=>{
 const el=e.target;
 if(el.id.startsWith('rl-')){RL.changed(el);return}
 if(el.id==='filter'){filter=el.value;idx=0}
 if(el.id==='runId'){submit('switch',{target:el.value}).catch(failure);return}
 if(el.id==='distance')meters=Number(el.value);
 if(el.id==='rule')limited=el.checked;
 render()
});
async function init(){
 if(offline){[standardRef,shortRef,grpoRef]=window.STUDIO_OFFLINE;ref=standardRef}
 else{
   [mine,standardRef,shortRef,grpoRef,resources]=await Promise.all([api('/api/state'),api('/api/reference'),api('/api/short'),api('/api/grpo'),api('/api/resources')]);
   ref=standardRef;page=mine.phase;if(page===4&&!mine.evaluation?.passed)page=3;
   if(mine.live==='V2'&&mine.calls.length){let w=mine.calls[0].world;meters=w.shops[1].m;limited=!!w.radius}
   setInterval(async()=>{if(!polling&&!pending&&mine?.job){polling=true;try{await refresh()}catch(e){failure(e)}finally{polling=false}}},700)
   window.addEventListener('focus',()=>{if(!pending&&!mine.job&&modeLive())refresh().catch(failure)});
 }
 if(['#grpo','#review'].includes(location.hash)||window.START_GRPO)page=8;
 if(location.hash==='#review')RL.openReport();
 if(!offline)window.addEventListener('hashchange',()=>{if(['#grpo','#review'].includes(location.hash)){if(location.hash==='#review')RL.openReport();reset(8);render()}});
 render()
}
init().catch(failure);

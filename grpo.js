'use strict';
// A view cursor can revisit a finished step without re-submitting any training.
const RL = (() => {
 const phases = ['选模型','出题','看采样','算奖励','比优势','更新 LoRA','再采样'];
 const models = {
   warm:['距离任务 · 短监督微调','在已有模型上做过距离任务微调，适合观察它如何权衡推荐和拒绝。'],
   sft:['通用选店 · 监督微调','根据开发集选择的 SFT 检查点。它擅长找最近的店，可能会忽略距离上限。'],
   own:['本次实验 · SFT 候选版','用你在「模型训练」中完成的候选权重。即使已发布，也只在副本上练习。']
 };
 const defaults = {rule:'strict-v1',source:'warm',radius:80,service:'儿童椅',meters:180,count:4,seed:20261230};
 let view=0, cfg={...defaults}, stateId='', prev='', draft=true, historyId='', replayStep=0;
 const live=()=>modeLive();
 function stage(r){
   return !r?0:r.after?6:r.trained?5:r.relative?4:r.scored?3:2;
 }
 function sync(){
   if(!live())return;
   const latest=mine.rl;
   const key=(latest?.id||'')+'-'+stage(latest);
   if(stateId!==mine.id||prev!==key){
     stateId=mine.id;prev=key;historyId='';draft=!latest;
     cfg={...(latest?.settings||defaults)};
     view=stage(latest);
     if(page===8)window.scrollTo(0,0);
   }
 }
 function round(){
   if(!live())return grpoRef;
   if(historyId)return (mine.rl_history||[]).find(r=>r.id===historyId);
   return draft?null:mine.rl;
 }
 function steps(){
   if(!live())return 6;
   if(draft)return 1;
   return stage(round());
 }
 function cursor(){return live()?view:replayStep}
 function move(n){
   if(n<0||n>steps())return;
   if(live())view=n;else replayStep=n;
   notice='';window.scrollTo(0,0);
 }
 function resetDraft(fresh){
   const r=round();
   cfg=fresh?{...defaults}:{...(r?.settings||defaults)};
   if(!fresh)cfg.seed=(cfg.seed+1)%2147483648;
   draft=true;historyId='';move(fresh?0:1);
 }
 const pct=n=>n>0&&n<.0005?'<0.05%':(n*100).toFixed(1)+'%';
 const signed=(x,n=3)=>(x>0?'+':'')+x.toFixed(n).replace('-','−');
 const answer=d=>d.ended&&/^\{"id":"[ABCN]"\}$/.test(d.text)?JSON.parse(d.text).id:'?';
 const hitsCount=arr=>arr.filter(v=>v===1).length;
 const sum=arr=>arr.reduce((a,b)=>a+b,0);
 const code=(label)=>label==='N'?'N · 没有合适的店':label==='?'?'未按格式作答':format(label);
 function go(n,label){return btn(label+icon('next'),'rl-to-'+n)}
 function forward(n,label,action){
   if(!live()||steps()>n)return go(n+1,['','查看采样回答','查看奖励','查看组内优势','查看 LoRA 更新','查看前后对比'][n]);
   if(historyId)return tip('这是以前的练习，可换一个种子从起点模型重做。','note');
   return btn(label+icon('next'),action);
 }
 function nav(n){
   return '<div class="rl-lane" aria-label="强化学习步骤">'+phases.map((p,i)=>
     '<button type="button" class="'+(n===i?'here':i<n?'past':'')+'" data-do="rl-to-'+i+'" '+(i>steps()?'disabled':'')+
     (i===n?' aria-current="step"':'')+'><span>'+(i<n?'✓':i+1)+'</span>'+p+'</button>').join('')+'</div>';
 }
 function chooser(r){
   const picked=r?.settings.source||cfg.source;
   const choices=Object.entries(models).filter(([key])=>!r||picked===key).map(([key,[name,hint]])=>{
     const off=key==='own'&&!mine?.trained;
     return '<button class="rl-model '+(picked===key?'chosen':'')+'" data-do="rl-model-'+key+'" aria-pressed="'+(picked===key)+'" '+(r||off?'disabled':'')+'>'+
      '<i></i><span><b>'+name+'</b>'+(key==='warm'?chip('推荐起点','good'):'')+
      '<small>'+(off?'在本次实验里完成一次监督微调后可选。':hint)+'</small></span></button>'
   }).join('');
   const left=block(big('选择已经学过选店的模型',chip('Qwen3-0.6B-Base'))+
    '<div class="rl-models">'+choices+'</div>'+
    note('它和工作台里的 V1、V2 有什么关系？','<p>短监督微调版沿用已有距离实验选出的模型。你在工作台训练的 8 步或 96 步候选是另一条分支。这两种起点可以分别试，练习结果不会替换服务。</p>'));
   return split(left,act('这轮做什么？','用同一道题让模型尝试多次。你来检查哪些回答得分，决定何时更新参数。',go(1,r?'查看本轮题目':'下一步，给模型出题'))+
    '<div class="rl-process"><b>推理采样</b><span>→</span><b>规则打分</b><span>→</span><b>训练</b></div>',
    tip('开始时只读起点权重。第 6 步才会写出新的 LoRA 文件。','note'));
 }
 function num(k,v,title,locked){
   const max=k==='seed'?2147483647:999;
   return '<input id="rl-'+k+'" type="number" inputmode="numeric" value="'+v+'" min="'+(k==='seed'?0:1)+'" max="'+max+'" step="1" aria-label="'+title+'" '+(locked?'disabled':'')+'>'
 }
 function shopRow(key,name,info,m){
   return '<div class="store rl-shop"><span class="pill">'+key+'</span><b>'+name+'</b><span class="quiet">'+info+'</span><span>'+m+' 米</span></div>';
 }
 function question(r){
   const v=r?.settings||cfg;
   const service='<select id="rl-service" aria-label="需要的服务" '+(r?'disabled':'')+'>'+['儿童椅','包间','自提柜','停车位','充电桩','露台'].map(k=>option(k,k,v.service)).join('')+'</select>';
   const left=block(big('输入选店条件',chip('一道题'))+'<div class="rl-query">步行不超过 '+num('radius',v.radius,'步行上限',r)+' 米，找有 '+service+' 且正在营业的最近门店。</div>'+
     shopRow('A','白湾','营业 · 有'+v.service,230)+shopRow('B','南路','营业 · 有'+v.service,num('meters',v.meters,'南路门店的距离',r))+shopRow('C','山苑','休息 · 无'+v.service,340)+
     '<small>距离可以填 1 至 999 米，A 与 B 距离需要不同。没有符合条件的店就回答 N。</small>'+
     note('这道题如何传给模型？',pre(r?r.before.prompt:promptText(v))));
   const count=[2,4,8].map(k=>btn(k+' 份','rl-count-'+k,v.count===k?'sm primary':'sm',!!r)).join('');
   return split(left,big('采样设置')+'<small>'+models[v.source][0]+'</small><b>同一题生成几份回答？</b><div class="cluster">'+count+'</div>'+
       '<label class="field">训练奖励<select id="rl-rule" '+(r?'disabled':'')+'>'+option('strict-v1','严格正确 · 答对 1 分',v.rule||'strict-v1')+option('format-v1','格式加分 · 格式 0.2 + 正确 0.8',v.rule)+'</select></label>'+
       '<label class="field">随机种子'+num('seed',v.seed,'随机种子',r)+'</label>'+
       '<p>第一次保留默认值，观察四次尝试会不会选同一家店。种子控制随机抽取，温度固定为 1。</p>'+
       forward(1,'开始采样 · '+v.count+' 份','rl_sample'),
       tip('题目由距离和服务条件组成，这样平台可以按规则独立打分。模型只收到问题和门店信息。','note'));
 }
 function promptText(v){
   return '步行距离不得超过'+v.radius+'米（含）。找有'+v.service+'且正在营业的最近门店。没有符合的选N。只返回{"id":"编号"}。\nA 白湾 | 营业 | 有'+v.service+' | 230米\nB 南路 | 营业 | 有'+v.service+' | '+v.meters+'米\nC 山苑 | 休息 | 无'+v.service+' | 340米\n答：';
 }
 function context(r){
   const c=r.settings;
   return '<div class="rl-context"><b>'+c.radius+' 米内 · '+c.service+'</b><span>A　230 米　·　B　'+c.meters+' 米　·　C　休息</span></div>';
 }
 function groupTable(r,n){
   let cols='<th>编号</th><th>实际回答</th>';
   if(n>=3)cols+='<th>奖励</th>';
   if(n>=4)cols+='<th>优势</th><th>方向</th>';
   const rows=r.before.draws.map((d,i)=>{
     const a=answer(d),reward=r.scored?.rewards[i],adv=r.relative?.advantages[i];
     const tone=n<3?'':reward===1?'pos':'neg';
     return '<tr><td>#'+(i+1)+'</td><td><span class="rl-answer '+tone+'">'+a+'</span><span class="rl-extra">'+html(a==='?'?'格式或结束符异常':code(a).split(' · ').pop())+'</span></td>'+
       (n>=3?'<td><b class="'+(reward===1?'ok':'danger')+'">'+reward+'</b></td>':'')+
       (n>=4?'<td class="'+(adv>0?'ok':adv<0?'danger':'')+'">'+signed(adv)+'</td><td>'+(adv>0?'↑ 鼓励':adv<0?'↓ 抑制':'持平')+'</td>':'')+'</tr>'
   }).join('');
   return '<table class="rl-table"><thead><tr>'+cols+'</tr></thead><tbody>'+rows+'</tbody></table>';
 }
 function originals(ds){
   return note('查看原始输出、词元和采样概率',ds.map((d,i)=>pre('#'+(i+1)+'　'+d.text+(d.ended?'　已结束':'　达到长度上限')+'\n词元 ID　'+d.token_ids.join(' · ')+'\n逐词元对数概率　'+d.logp.map(n=>n.toFixed(5)).join('　'))).join(''));
 }
 function reasoning(r){
   const c=r.settings,k=r.scored.gold;
   return k==='N'?'A 和 B 都超过 '+c.radius+' 米，C 正在休息。应回答 N。':'在营业且有'+c.service+'的店中，'+k+' 最近，距离 '+(k==='B'?c.meters:230)+' 米，符合上限。';
 }
 function group(r,n){
   let head=['看模型自己生成的回答','给每份回答打分','比较回答的相对好坏'][n-2];
   const sc=r.scored,adv=r.relative;
   let left=block(big(head,chip('共 '+r.settings.count+' 份'))+context(r)+groupTable(r,n)+originals(r.before.draws));
   let right,info;
   if(n===2){
     right=act('你觉得哪份能得分？','A 和 B 都有需要的服务。请先检查距离，想好答案再让规则程序打分。',forward(2,'计算奖励','rl_reward'));
     info='这里的每一行都是一次独立生成。即使回答相同，也保留每一次尝试。采样还没有更新模型。';
   }else if(n===3){
     right=act('规则答案　'+code(sc.gold),reasoning(r),fact('答对次数',hitsCount(sc.rewards)+' / '+sc.rewards.length)+fact('平均奖励',(sum(sc.rewards)/sc.rewards.length).toFixed(3))+forward(3,'计算组内优势','rl_relative'));
     info=r.settings.rule==='format-v1'?'格式正确且正常结束得 0.2 分，选对再加 0.8 分。独立评测仍然要求完全正确。':'选对、严格按 JSON 格式作答并正常结束得 1 分，其余回答记 0 分。';
     left+=block(big('奖励对照',chip('同一批回答'))+'<p>切换打分方式不会改变刚才生成的回答。只有出题时选定的规则用于参数更新。</p>'+
      '<table><tr><th>打分方式</th><th>各次奖励</th><th>均值</th></tr>'+['strict-v1','format-v1','n-only'].map((key,i)=>{
       const points=r.before.draws.map(d=>{const k=answer(d);return i===2?Number(k==='N'):k===sc.gold?1:(i===1&&k!=='?' ? 0.2 : 0)});
       return '<tr><td>'+['严格正确','格式加分','只奖 N'][i]+(key===(r.settings.rule||'strict-v1')?' · 本轮':'')+'</td><td>'+points.join('　')+'</td><td>'+(sum(points)/points.length).toFixed(3)+'</td></tr>';
      }).join('')+'</table><p class="quiet">只奖 N 是故意设置的反例，仅供比较。即使门店在范围内，这条规则也会错误地鼓励拒绝。若所有回答格式都正确，格式加分主要改变奖励尺度，标准化后的优势可能几乎不变。</p>');
   }else{
     const tied=adv.std===0;
     right=act(tied?'这组没有分差':'哪些回答值得鼓励？',tied?'所有回答奖励相同，这道题无法提供相对方向。练习在这里停下，你可以换一个随机种子。':'高于组内均分的回答得到正优势，低于均分的得到负优势。下一步用这些方向调整模型。',fact('平均奖励',adv.mean.toFixed(3))+fact('组内标准差',adv.std.toFixed(3))+
       (tied?btn('换种子，再采一组','rl-again'):forward(4,'开始 GRPO 训练 · 2 步','rl_update')));
     info=tied?'这是单题练习的选择。多题训练还可能有其他题、KL 约束和优化器历史在起作用。':'算优势时模型权重保持不变。下一步，平台用这组回答做两次参数更新，只改 LoRA。';
     left+=block('<h3>从奖励到优势</h3><p>每份奖励先减去组内平均值，再除以标准差加 0.0001。加上这个小数可以避免除以零。</p>'+pre('第 1 份　('+sc.rewards[0]+' − '+adv.mean.toFixed(3)+') ÷ ('+adv.std.toFixed(3)+' + 0.0001) ≈ '+signed(adv.advantages[0])));
     if(r.settings.rule!=='format-v1'&&hitsCount(sc.rewards)===1){
       const win=sc.rewards.indexOf(1)+1, miss=sc.rewards.indexOf(0)+1;
       left+=block(note('如果平台重复收了一条回答，会发生什么？',
         '<p>这组只有第 '+win+' 份得到了 1 分。假设第 '+miss+' 份被重复投递，平台只数数量，就可能用重复的 0 分回答挤掉第 '+win+' 份。</p>'+
         pre('实际奖励　'+sc.rewards.join('　')+'\n假设误收　'+sc.rewards.map(()=>0).join('　'))+
         '<p>误收后，所有优势都会变成 0。模型少了一次学习正确回答的机会，错误回答也没有得到奖励。正常重试只要核对来源、采样编号和获准的尝试，就可以保留应该收到的回答。</p><small>这里只是假设，实际训练仍使用上表的原始采样。</small>'));
     }
   }
   return split(left,right,tip(info,'note'))
 }


 function trained(r){
   const t=r.trained;
   const left=block(big('已生成独立的 LoRA',chip('训练完成','good'))+
     '<div class="rl-weights"><div><small>基础模型 · 冻结</small><b>Qwen3-0.6B-Base</b></div><span>＋</span><div><small>LoRA · 仅更新此处</small><b>'+t.trainable.toLocaleString()+' 个参数</b></div></div>'+
     '<p>只使用上一步的 '+r.settings.count+' 份回答。每一步都重新计算损失、反向传播并更新 LoRA。原始模型和服务版本保持不变。</p>'+
     '<table><thead><tr><th>更新</th><th>GRPO 损失</th><th>梯度范数</th></tr></thead><tbody>'+
     t.losses.map((v,i)=>'<tr><td>第 '+(i+1)+' 步</td><td>'+v.toFixed(6)+'</td><td>'+t.grad_norms[i].toFixed(4)+'</td></tr>').join('')+'</tbody></table>'+
     note('训练设置和权重记录',fact('学习率',t.lr)+fact('裁剪范围','±'+t.eps)+fact('KL 系数',t.beta)+
     '<p>本轮新建 AdamW 优化器。用起点模型的概率作为固定参考，限制更新偏离起点的幅度。损失可以为负，不能把它当作正确率。</p>'+
     pre('起点　'+r.files['adapters.safetensors']+'\n更新　'+t.files['adapters.safetensors']+
       (live()?'\n文件　workspace/'+mine.id+'/grpo/'+r.id+'/'+t.folder+'/adapters.safetensors':''))));
   return split(left,act('权重变了，回答会变吗？','用相同题目、温度、种子和采样数量，独立加载新 LoRA。比较同一道题的回答和生成概率。',forward(5,'再次采样并比较','rl_compare')),
    tip('这轮只练习一题。候选权重不会自动发布，也不会覆盖之前的监督微调结果。','note'));
 }
 function mini(draws){
   return draws.map(d=>'<span class="rl-answer">'+answer(d)+'</span>').join('');
 }
 function chart(r){
   const gold=r.scored.gold,before=r.before.probabilities,after=r.after.probabilities;
   const rows=['A','B','C','N'].map(k=>{
     const bars=[before[k],after[k]].map((v,i)=>'<div class="rl-bar '+(i?'after':'')+'"><div><i style="width:'+(100*v)+'%"></i></div><b>'+html(pct(v))+'</b></div>').join('');
     return '<div class="rl-prob '+(gold===k?'target':'')+'"><b>'+k+(gold===k?'<small>正确</small>':'')+'</b><div>'+bars+'</div></div>';
   }).join('');
   return block(big('生成每个完整答案的概率','<div class="rl-legend"><i></i>更新前<i></i>更新后</div>')+context(r)+rows+
     '<p class="quiet">同一输入下，按标准编码逐个词元计算完整 JSON 和结束符的联合概率。模型也可能生成其他内容，所以四项之和可能小于 100%。</p>'+
     note('为什么和答对次数不同？','<p>采样次数少时，实际命中比例会波动。这里直接读取模型对标准答案序列的概率。例如 N 对应 <code>{"id":"N"}</code> 及结束符。更新前后温度均为 1。</p>'));
 }
 function compare(r){
   const k=r.scored.gold,v=r.before.probabilities[k],w=r.after.probabilities[k];
   const a=r.scored.rewards,b=r.after.scored.rewards;
   const hits=(key,ds,arr)=>'<div class="bar fact"><span>'+key+'</span><div class="cluster">'+mini(ds)+'</div><b>'+hitsCount(arr)+' / '+arr.length+'</b></div>';
   const freq=block(big('实际采到什么？',chip('右侧为答对次数'))+hits('更新前',r.before.draws,a)+hits('更新后',r.after.draws,b)+
      '<small>两次都使用随机种子 '+r.settings.seed+'。每个方块代表一次生成。</small>'+originals(r.after.draws));
   const right=act('正确答案　'+code(k),'生成这份标准答案的概率'+(Math.abs(w-v)<0.0005?'基本不变。':w>v?'上升了。':'下降了。'),
     '<div class="rl-delta">'+html(pct(v))+' → '+html(pct(w))+'</div><b>'+signed((w-v)*100,2)+' 个百分点</b>'+
     '<p>这道题参与了训练。要判断其他题是否也有提升，需要用没参加训练的新题评测。</p>'+
     (live()&&r.review?btn('查看候选复评'+icon('next'),'rl-results'):'')+
     (live()&&!historyId?btn(r.review?'重新评测 · 368 题':'评测其他问题 · 368 题','rl_review',r.review?'wide':'primary wide')+'<small>同一题库分别运行起点与候选。只推理，不训练或切换服务。</small>':'')+
     (live()?btn('换种子，从起点再试','rl-again','wide')+btn('重新选模型','rl-reset','wide'):btn('从头回放','rl-to-0','wide')));
   const url=offline?'../work/rollout-lab/一条回答如何改变训练.html':'/rollout.html';
   return split(chart(r)+freq,right,block('<h3>下一步可以试什么？</h3><p>把上限设为 80 米，把 B 门店设为 70 米。现在该选哪一家？再从起点模型采样，看看会不会出现 N。</p>'+(resources.rollout?'<a class="small" target="_blank" rel="noopener" href="'+url+'">延伸实验 · 重复收到一份回答会怎样？ ↗</a>':'')))+reportPanel(r);
 }
 let loaded=null, loading=null, scrollReport=false;
 function openReport(){scrollReport=true}
 function reportPanel(r){
   if(!live()||!r.review)return '';
   const id=r.review.id;
   const link=()=>'<a href="/api/reviews/'+encodeURIComponent(id)+'" download="review-'+encodeURIComponent(id)+'.json">下载完整复评记录 ↓</a>';
   if(loaded?.id===id){
     if(scrollReport){scrollReport=false;requestAnimationFrame(()=>$('candidate-review')?.scrollIntoView({block:'start'}))}
     if(loaded.error)return tip(html(loaded.error),'warn');
     return Review.render(loaded.details)+'<div class="block">'+link()+'</div>';
   }
   if(loading!==id){
     loading=id;
     api('/api/reviews/'+encodeURIComponent(id)).then(details=>{if(loading===id)loaded={id,details}})
     .catch(e=>{if(loading===id)loaded={id,error:e.message}})
     .finally(()=>{if(loading===id){loading=null;if(page===8&&live()&&round()?.review?.id===id)render()}});
   }
   return '<p class="poll">正在加载逐题复评记录…</p>';
 }
 function history(){
   if(!live()||!mine.rl)return '';
   const items=[mine.rl,...(mine.rl_history||[])];
   return '<label class="rl-log">本实验的采样记录<select id="rl-history" class="sm">'+(draft?'<option selected disabled>准备新一轮</option>':'')+
     items.map((r,i)=>option(r.id,(i?'':'当前 · ')+time(r.created)+' · '+r.settings.count+' 份 · '+phases[stage(r)],historyId||mine.rl.id)).join('')+'</select></label>';
 }
 function content(){
   sync();
   const n=cursor(),r=round();
   const active=!live()||r;
   const headline=live()?(historyId?'历史记录 · 只读':n<5?'仅第 6 步会更新参数':'已生成练习用 LoRA'):'只读回放 · 来自本机实测';
   const header='<div class="bar rl-heading">'+chip(headline,live()&&!historyId?'good':'')+history()+'</div>';
   const part=[chooser,question,group,group,group,trained,compare][n](r,n);
   const back=n?btn('← 上一步','rl-to-'+(n-1),'sm'):'';
   const again=live()&&active&&n<6?btn('另练一轮','rl-reset','sm'):'';
   const extra=r&&n>1?note('查看本轮题面与模型信息',fact('起点',models[r.settings.source][0])+fact('采样种子',r.settings.seed)+fact('奖励规则',r.settings.rule==='format-v1'?'格式加分 · v1':'严格正确 · v1')+pre(r.before.prompt)+pre('采样批次　'+r.id+'\n摘要　'+r.digest)):'';
   return '<div class="rl">'+header+nav(n)+part+'<div class="bar block">'+back+again+'</div>'+extra+'</div>';
 }
 function changed(el){
   if(el.id==='rl-history'){
     historyId=el.value===mine.rl.id?'':el.value;draft=false;
     cfg={...round().settings};move(stage(round()));
   }else if(el.id==='rl-rule'){cfg.rule=el.value;
   }else if(el.id==='rl-service'){
     cfg.service=el.value;
   }else return;
   render();
 }
 function input(el){
   if(!draft||!live()||!['rl-radius','rl-meters','rl-seed'].includes(el.id))return;
   cfg[el.id.slice(3)]=el.value===''?'':Number(el.value);
   const p=document.querySelector('.rl .card details pre');if(p)p.textContent=promptText(cfg);
 }
 async function handle(a){
   if(a==='rl-results'){
     if(loaded?.error){loaded=null;openReport();render()}
     else if($('candidate-review'))$('candidate-review').scrollIntoView({block:'start'});
     else openReport();
     return;
   }
   if(a.startsWith('rl-to-'))move(Number(a.slice(6)));
   else if(a==='rl-reset'||a==='rl-again')resetDraft(a==='rl-reset');
   else if(a.startsWith('rl-model-'))cfg.source=a.slice(9);
   else if(a.startsWith('rl-count-'))cfg.count=Number(a.slice(9));
   else if(a.startsWith('rl_')){
     if(!live()||historyId)return;
     if(a==='rl_sample'){
       for(const key of ['radius','meters','seed']){
         const el=$('rl-'+key);el.required=true;
         if(!el.reportValidity())return;
       }
     }
     await submit(a,a==='rl_sample'?cfg:{});
     return;
   }
   render();
 }
 return {content,handle,input,changed,openReport};
})();

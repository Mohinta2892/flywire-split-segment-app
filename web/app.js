const T=new URLSearchParams(location.search).get('token'),$=i=>document.getElementById(i);
$('help').href='help?token='+encodeURIComponent(T);
$('cl-csv-link').href='api/changelog.csv?token='+encodeURIComponent(T);
const api=async(p,b)=>{const r=await fetch(p,{method:b?'POST':'GET',headers:{'X-Token':T},body:b&&JSON.stringify(b)});const j=await r.json();
 if(!r.ok)throw new Error(j.error||r.status);return j};
const LABEL={queued:'Queued',previewing:'Previewing',splitting:'Splitting',preview_passed:'Preview passed',preview_failed:'Preview failed',split:'Split',
 not_separated:'Split, sides not separated',failed:'Failed',unknown:'Outcome unknown',hot:'Merge points found'};
const CLS={hot:'good',preview_passed:'good',split:'good',preview_failed:'bad',failed:'bad',unknown:'bad',not_separated:'bad',queued:'busy',previewing:'busy',splitting:'busy'};
const el=(t,txt,c)=>{const e=document.createElement(t);if(txt!=null)e.textContent=txt;if(c)e.className=c;return e};
const safe=f=>async()=>{try{$('err').textContent='';await f();await draw()}catch(e){$('err').textContent=e.message}};
const btn=(txt,fn,c)=>{const b=el('button',txt,c);b.onclick=safe(fn);return b};
/* Each ID gets a colour from its digits, the same in every table */
const hue=id=>{let h=0;for(const c of String(id))h=(h*31+c.charCodeAt(0))>>>0;return Math.round(h*137.5)%360};
const tint=(e,id)=>{e.style.setProperty('--h',hue(id));return e};
const chip=id=>tint(el('span',id,'seg'),id);
const idCell=ids=>{const td=el('td',null,'id');String(ids??'').split(/[\s,]+/).filter(Boolean).forEach(x=>td.append(chip(x)));return td};
/* Bar showing how big each piece of a cut is, in L2 nodes */
const sizes=pieces=>{const bar=el('div',null,'sizes');pieces.forEach(([id,n])=>{const i=tint(el('i'),id);i.style.flexGrow=n;i.title=`${id}: ${n} L2`;bar.append(i)});return bar};

const tipBox=$('tooltip');let pinnedTip=null;
function showTip(target){
  const txt=target&&target.dataset?target.dataset.tip:'';
  if(!txt){tipBox.classList.remove('show');return}
  tipBox.textContent=txt;tipBox.classList.add('show');
  const r=target.getBoundingClientRect(),tr=tipBox.getBoundingClientRect();
  let left=r.left+r.width/2-tr.width/2;
  left=Math.max(10,Math.min(window.innerWidth-tr.width-10,left));
  let top=r.top-tr.height-8;
  if(top<10)top=r.bottom+8;
  tipBox.style.left=left+'px';tipBox.style.top=top+'px';
}
function hideTip(){pinnedTip=null;tipBox.classList.remove('show')}
document.addEventListener('mouseover',e=>{const t=e.target.closest('.tip');if(t)showTip(t)});
document.addEventListener('mouseout',e=>{const t=e.target.closest('.tip');if(t&&t!==pinnedTip)tipBox.classList.remove('show')});
document.addEventListener('focusin',e=>{const t=e.target.closest('.tip');if(t)showTip(t)});
document.addEventListener('focusout',e=>{if(e.target.closest('.tip'))hideTip()});
document.addEventListener('click',e=>{const t=e.target.closest('.tip');if(t){e.preventDefault();e.stopPropagation();pinnedTip=t;showTip(t)}else if(pinnedTip){hideTip()}});

function copyText(text,b){const done=()=>{if(b){const orig=b.textContent;b.textContent='Copied';setTimeout(()=>b.textContent=orig,1500)}};
 if(navigator.clipboard&&window.isSecureContext)return navigator.clipboard.writeText(text).then(done,()=>fallback());fallback();
 function fallback(){const a=el('textarea');a.value=text;a.style.position='fixed';a.style.opacity='0';document.body.append(a);a.select();
  try{document.execCommand('copy');done()}catch(e){prompt('Copy with Ctrl+C / Cmd+C:',text)}a.remove()}}
const edit=(r,n)=>confirm(n>1?`Up to ${2**n-1} real edits over ${n} rounds, starting with ${r}. Later rounds start without asking. Continue?`:`Real edit on ${r}. It can't be cancelled. Continue?`);
function hint(){const n=+$('rounds').value||1;$('hint').textContent=(n>1?`Up to ${2**n-1} edits and ${2**n} large pieces. `:'')+($('preview').checked
 ?(n>1?'Each cut is previewed first and made without asking if its preview passes.':'The cut is made without asking if its preview passes.')
 :(n>1?'No previews: every cut is made without asking, after one confirmation.':'No preview: the cut is made after one confirmation.'))}
/* Likely merge points on a segment, each with its preview and a button that really splits there */
const spots=j=>{const ol=el('ol',null,'spots');j.candidates.forEach((c,i)=>{const li=el('li'),at=c.voxel.join(', ');
 li.append(el('strong',c.why),el('div',`at ${at} (voxels of ${c.res.join(' x ')} nm)`),
  el('div',c.passed?`Clean cut: ${c.sizes[0]} / ${c.sizes[1]} L2`:c.error?`Preview error: ${c.error}`:'No clean cut here','hint'));
 const copy=el('button','Copy position','copy');copy.onclick=()=>copyText(at,copy);li.append(copy);
 if(c.passed&&j.status=='hot')li.append(btn('Split here',()=>confirm(`Real edit on ${j.root} at ${at}. It can't be cancelled. Continue?`)?api('/api/act',{id:j.id,action:'split_at',pick:i}):0,'danger'));
 ol.append(li)});return ol};
function row(j,now,depth){const r=el('tr'),seg=el('td',null,'id'),st=el('td'),a=el('td'),n=j.rounds||1;seg.style.paddingLeft=14+Math.max(0,depth-1)*24+'px';if(depth)seg.append(el('span',null,'branch'));seg.append(chip(j.root));
 if(depth+n>1)seg.append(el('span',`Round ${depth+1} of ${depth+n}`,'round'));
 st.append(el('span',LABEL[j.status]||j.status,'s '+(CLS[j.status]||'')));
 if(CLS[j.status]=='busy')st.append(el('div',Math.round(now-j.started)+' s','time'));
 if(j.status=='preview_passed')a.append(btn('Split',()=>edit(j.root,n)?api('/api/act',{id:j.id,action:'split'}):0,'danger'));
 if(j.status=='unknown')a.append(btn('Re-check',()=>api('/api/act',{id:j.id,action:'recheck'})));
 const m=el('td',null,'msg');m.append(el('span',j.message));
 if(j.message){const b=el('button','Copy','copy');b.title='Copy the full result, including any raw server error';
  b.onclick=()=>copyText(`${j.sample} ${j.root} ${LABEL[j.status]||j.status}\n${j.message}`+(j.detail?`\n\nFull error:\n${j.detail}`:''),b);m.append(b)}
 if(j.pieces)m.append(sizes(j.pieces));
 if(j.candidates)m.append(spots(j));
 r.append(el('td',j.sample),seg,st,m,a);return r}
const selecting=()=>{const s=getSelection();return s&&!s.isCollapsed&&$('jobs').contains(s.anchorNode)};
async function draw(){const d=await api('/api/state');if(selecting())return;const s=$('sample');if(!s.options.length)for(const x of d.samples)s.append(new Option(x,x));$('rounds').max=d.max_rounds;
 const t=$('jobs'),h=el('tr');for(const x of['Sample','Segment','Status','Result',''])h.append(el('th',x));t.replaceChildren(h);
 if(!d.jobs.length){const r=el('tr'),c=el('td','No jobs yet. Enter a segment ID above and press Start.','empty');c.colSpan=5;r.append(c);t.append(r)}
 const kids={};for(const j of d.jobs)(kids[j.parent]??=[]).push(j);
 const walk=(j,depth)=>{t.append(row(j,d.now,depth));(kids[j.id]||[]).forEach(c=>walk(c,depth+1))};
 d.jobs.filter(j=>j.parent==null).reverse().forEach(j=>walk(j,0))}
$('f').oninput=hint;hint();
$('hot').onclick=safe(async()=>{const root=$('root').value.trim();if(!root){$('root').focus();throw new Error('Enter a segment ID first.')}
 await api('/api/start',{sample:$('sample').value,root,preview:true,hot:true});$('root').value=''});
$('f').onsubmit=e=>{e.preventDefault();safe(async()=>{const root=$('root').value.trim(),preview=$('preview').checked,rounds=+$('rounds').value;if(!preview&&!edit(root,rounds))return;
 await api('/api/start',{sample:$('sample').value,root,preview,rounds});$('root').value=''})()};
draw().catch(e=>$('err').textContent=e.message);setInterval(()=>draw().catch(e=>$('err').textContent='Lost contact with the server: '+e.message),3000);

document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(x=>x.classList.remove('active'));
  b.classList.add('active');$('panel-'+b.dataset.tab).classList.add('active');
});

document.querySelectorAll('.subpill').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.subpill').forEach(x=>x.classList.remove('active'));
  b.classList.add('active');
  const v=b.dataset.subview;
  document.querySelectorAll('.subsec').forEach(s=>{
    s.classList.toggle('hide',v!=='all'&&s.dataset.sec!==v);
  });
});

let cmCache=null,cmSplits=[],cmMerges=[],cmRenderedKey='',cmConfiguredSet=new Set();
let expPlan=[],expRenderedKey='',clEntries=[],clRenderedKey='';
const cmSafe=f=>async()=>{try{$('cm-err').textContent='';await f()}catch(e){$('cm-err').textContent=e.message}};
const expSafe=f=>async()=>{try{$('exp-err').textContent='';await f()}catch(e){$('exp-err').textContent=e.message}};

function updateActiveProjectBadge(name,configured){
  const b=$('cm-active-badge');
  if(!b)return;
  b.classList.remove('good','busy');
  if(!name||name==='+ Custom Project'){
    b.textContent='No active project';
  }else if(configured){
    b.textContent=`Active: ${name}`;
    b.classList.add('good');
  }else{
    b.textContent=`Setup needed: ${name}`;
    b.classList.add('busy');
  }
}

function fillProjectForm(name,d){
  const projects=d.projects||{},samples=d.sample_datastacks||{},defaultSrv=d.default_server||'';
  const cfg=projects[name];
  updateActiveProjectBadge(name,!!cfg);
  $('cm-probe-msg').textContent='';$('cm-probe-msg').classList.remove('ok');
  if(!cfg){
    $('cm-name').value=(name&&name!=='+ Custom Project')?name:'';
    $('cm-ds').value=samples[name]||'';
    $('cm-srv').value=defaultSrv;
    $('cm-url').value='';$('cm-pid').value='15';$('cm-tok').value='';
    $('cm-http-user').value='';$('cm-http-pass').value='';
    $('cm-res').value='';$('cm-cave-res').value='';$('cm-unit').value='nm';
    $('cm-proj-info').textContent=`First-time setup for "${name||'new project'}": enter your CATMAID credentials below and click Verify Connection & Query.`;
    $('cm-setup-box').classList.remove('hide');
    return;
  }
  $('cm-name').value=name;$('cm-ds').value=cfg.cave_datastack||samples[name]||'';$('cm-srv').value=cfg.cave_server_address||defaultSrv;
  $('cm-url').value=cfg.catmaid_url||'';$('cm-pid').value=cfg.catmaid_project_id||15;$('cm-tok').value='';
  $('cm-http-user').value=cfg.catmaid_http_user||'';$('cm-http-pass').value='';
  $('cm-res').value=(cfg.catmaid_resolution_nm||[]).join(',');$('cm-cave-res').value=(cfg.cave_resolution_nm||[]).join(',');
  $('cm-unit').value=cfg.catmaid_coord_unit||'nm';
  $('cm-proj-info').textContent=`Loaded saved profile: ${name} | Datastack: ${$('cm-ds').value} | CATMAID res: [${$('cm-res').value}] nm | CAVE res: [${$('cm-cave-res').value}] nm`;
}

function updateCmCounts(){
  const nS=cmSplits.filter(x=>x.approve).length,nM=cmMerges.filter(x=>x.approve).length;
  $('cm-exec-summary').textContent=`Selected for execution: ${nS} split(s) and ${nM} merge(s) (unchecked rows are skipped).`;
}
function visibleSplitIndices(){
  const q=($('cm-split-filter').value||'').trim().toLowerCase();
  return cmSplits.map((r,i)=>({r,i})).filter(({r})=>!q||[r.target_root_id,r.source_skid,r.sink_skids].join(' ').toLowerCase().includes(q)).map(x=>x.i);
}
function visibleMergeIndices(){
  const q=($('cm-merge-filter').value||'').trim().toLowerCase();
  return cmMerges.map((r,i)=>({r,i})).filter(({r})=>!q||[r.skeleton_id,r.primary_root_id,r.fragment_root_id].join(' ').toLowerCase().includes(q)).map(x=>x.i);
}
function drawSplitsTable(){
  const vis=visibleSplitIndices();
  const nSel=cmSplits.filter(x=>x.approve).length;
  $('cm-splits-count').textContent=`Selected: ${nSel} / ${cmSplits.length} (showing ${vis.length})`;
  updateCmCounts();
  const st=$('cm-splits-tbl'),sh=el('tr');
  ['Approve','CAVE Root ID','Source Skid','Sink Skids','Source / Sink Nodes','3D Preview'].forEach(x=>sh.append(el('th',x)));
  st.replaceChildren(sh);
  if(!vis.length){const r=el('tr'),c=el('td',cmSplits.length?'No splits match your filter.':'No false merges detected (0 splits needed).','empty');c.colSpan=6;r.append(c);st.append(r);return}
  vis.forEach(idx=>{
    const row=cmSplits[idx];
    const r=el('tr'),cb=el('input');cb.type='checkbox';cb.checked=!!row.approve;
    cb.onchange=()=>{cmSplits[idx].approve=cb.checked;const n=cmSplits.filter(x=>x.approve).length;$('cm-splits-count').textContent=`Selected: ${n} / ${cmSplits.length} (showing ${vis.length})`;updateCmCounts()};
    const tdCb=el('td');tdCb.append(cb);
    const tdAct=el('td'),out=el('span',null,'msg');
    const pb=el('button','Preview 3D');
    pb.onclick=cmSafe(async()=>{
      pb.disabled=true;out.textContent=' Querying CAVE...';
      try{
        const res=await api('/api/catmaid/preview_split',row);
        out.textContent=res.split_valid?` Valid (${res.predicted_component_count} pieces)`:' Invalid cut';
        const a=el('a','Open Neuroglancer','ngl');a.href=res.neuroglancer_url;a.target='_blank';a.rel='noopener';out.append(a);
      }finally{pb.disabled=false}
    });
    tdAct.append(pb,out);
    r.append(tdCb,idCell(row.target_root_id),el('td',String(row.source_skid),'id'),el('td',String(row.sink_skids),'id'),
             el('td',`${row.source_nodes} / ${row.sink_nodes}`),tdAct);
    st.append(r);
  });
}
function drawMergesTable(){
  const vis=visibleMergeIndices();
  const nSel=cmMerges.filter(x=>x.approve).length;
  $('cm-merges-count').textContent=`Selected: ${nSel} / ${cmMerges.length} (showing ${vis.length})`;
  updateCmCounts();
  const mt=$('cm-merges-tbl'),mh=el('tr');
  ['Approve','CATMAID Skid','Primary Root ID','Fragment Root ID','Primary / Fragment Nodes'].forEach(x=>mh.append(el('th',x)));
  mt.replaceChildren(mh);
  if(!vis.length){const r=el('tr'),c=el('td',cmMerges.length?'No merges match your filter.':'No false splits detected (0 merges needed).','empty');c.colSpan=5;r.append(c);mt.append(r);return}
  vis.forEach(idx=>{
    const row=cmMerges[idx];
    const r=el('tr'),cb=el('input');cb.type='checkbox';cb.checked=!!row.approve;
    cb.onchange=()=>{cmMerges[idx].approve=cb.checked;const n=cmMerges.filter(x=>x.approve).length;$('cm-merges-count').textContent=`Selected: ${n} / ${cmMerges.length} (showing ${vis.length})`;updateCmCounts()};
    const tdCb=el('td');tdCb.append(cb);
    r.append(tdCb,el('td',String(row.skeleton_id),'id'),idCell(row.primary_root_id),idCell(row.fragment_root_id),
             el('td',`${row.primary_nodes} / ${row.fragment_nodes}`));
    mt.append(r);
  });
}
$('cm-split-filter').oninput=drawSplitsTable;
$('cm-splits-none').onclick=()=>{cmSplits.forEach(x=>x.approve=false);drawSplitsTable()};
$('cm-splits-vis').onclick=()=>{visibleSplitIndices().forEach(i=>cmSplits[i].approve=true);drawSplitsTable()};
$('cm-merge-filter').oninput=drawMergesTable;
$('cm-merges-none').onclick=()=>{cmMerges.forEach(x=>x.approve=false);drawMergesTable()};
$('cm-merges-vis').onclick=()=>{visibleMergeIndices().forEach(i=>cmMerges[i].approve=true);drawMergesTable()};

function renderCatmaidTables(d){
  const key=JSON.stringify([d.status,d.summary,d.splits.length,d.merges.length,d.audit.length]);
  if(key===cmRenderedKey)return;
  cmRenderedKey=key;
  if(!d.summary){$('cm-results').classList.add('hide');return}
  $('cm-results').classList.remove('hide');
  cmSplits=d.splits.map(x=>({...x}));cmMerges=d.merges.map(x=>({...x}));

  const m=$('cm-metrics');m.replaceChildren();
  [['Skeletons Loaded',d.summary.total_skeletons],['Clean 1-to-1',d.summary.clean_1to1_skeletons],
   ['Planned Splits',d.summary.planned_splits],['Planned Merges',d.summary.planned_merges]].forEach(([lbl,val])=>{
    const c=el('div',null,'metric');c.append(el('div',lbl,'hint'),el('div',String(val),'v'));m.append(c);
  });

  drawSplitsTable();
  drawMergesTable();

  if(d.audit&&d.audit.length){
    $('cm-audit-wrap').classList.remove('hide');
    const at=$('cm-audit-tbl'),ah=el('tr');
    ['Action','Status','Skeleton ID','Old Root','New Root(s)','Op ID / Error'].forEach(x=>ah.append(el('th',x)));
    at.replaceChildren(ah);
    d.audit.forEach(a=>{
      const r=el('tr');
      r.append(el('td',a.action),el('td',a.status),el('td',String(a.skeleton_id),'id'),idCell(a.old_root_id),
               idCell(a.new_root_ids),el('td',a.error||String(a.operation_id||''),'msg'));
      at.append(r);
    });
  }else{$('cm-audit-wrap').classList.add('hide')}
}

function formatSec(sec){
  if(sec==null||isNaN(sec))return '';
  return sec<60?`${Number(sec).toFixed(1)} s`:`${Math.floor(sec/60)}m ${(sec%60).toFixed(1)}s`;
}

function renderExportProgress(d){
  const wrap=$('exp-prog-wrap'),st=$('exp-status'),pctLbl=$('exp-pct-lbl'),badge=$('exp-time-badge'),fill=$('exp-pbar-fill');
  const active=(d.export_status==='loading'||d.export_status==='executing');
  const txt=d.export_progress||d.export_message||'';
  if(!txt&&d.export_status==='idle'){wrap.classList.add('hide');return}
  wrap.classList.remove('hide');
  st.textContent=txt;
  const pct=Math.max(0,Math.min(100,Number(d.export_pct||0)));
  fill.style.width=pct+'%';
  fill.classList.remove('done','fail');
  badge.classList.remove('hide','good','bad','busy');
  if(active){
    pctLbl.textContent=pct+'%';
    badge.textContent='Running: '+formatSec(d.export_running_sec||0);
    badge.classList.add('busy');
  }else if(d.export_status==='ready'||d.export_status==='done'){
    fill.classList.add('done');
    pctLbl.textContent='100%';
    if(d.export_elapsed_sec!=null){
      badge.textContent='Executed in '+formatSec(d.export_elapsed_sec);
      badge.classList.add('good');
    }else{badge.classList.add('hide')}
  }else if(d.export_status==='failed'){
    fill.classList.add('fail');
    pctLbl.textContent='';
    if(d.export_elapsed_sec!=null){
      badge.textContent='Failed after '+formatSec(d.export_elapsed_sec);
      badge.classList.add('bad');
    }else{badge.classList.add('hide')}
  }else{
    pctLbl.textContent='';
    badge.classList.add('hide');
  }
}

function updateExpExecButton(busy){
  const selectable=expPlan.filter(x=>x.fragment_count>0);
  const nApp=selectable.filter(x=>x.approve).length;
  $('exp-sel-count').textContent=`Selected: ${nApp} / ${selectable.length}`;
  $('exp-exec-btn').textContent=`Export Approved Skeletons to CATMAID (${nApp})`;
  $('exp-exec-btn').disabled=!!busy||nApp===0;
  const hc=$('exp-head-check');
  if(hc){
    hc.disabled=selectable.length===0;
    hc.checked=selectable.length>0&&nApp===selectable.length;
    hc.indeterminate=nApp>0&&nApp<selectable.length;
  }
}

function drawExportPlanTable(){
  if(!expPlan.length){
    $('exp-results').classList.add('hide');
    updateExpExecButton(false);
    return;
  }
  $('exp-results').classList.remove('hide');
  const et=$('exp-tbl'),eh=el('tr');
  const thChk=el('th');
  const lblChk=el('label',null,'th-check');
  const headCb=el('input');headCb.type='checkbox';headCb.id='exp-head-check';
  headCb.onchange=()=>{
    const checked=headCb.checked;
    expPlan.forEach(row=>{if(row.fragment_count>0)row.approve=checked});
    drawExportPlanTable();
  };
  lblChk.append(headCb,document.createTextNode(' Approve'));
  thChk.append(lblChk);
  eh.append(thChk);
  ['CAVE Root ID','Match Type','Paired CATMAID SKID(s)','Kept / Total Nodes','Neuron / Fragment Name(s)',''].forEach(x=>eh.append(el('th',x)));
  et.replaceChildren(eh);
  expPlan.forEach((row,idx)=>{
    const r=el('tr'),cb=el('input');cb.type='checkbox';
    const canApprove=row.fragment_count>0;
    if(!canApprove)row.approve=false;
    cb.checked=!!row.approve&&canApprove;
    cb.disabled=!canApprove;
    cb.onchange=()=>{expPlan[idx].approve=cb.checked;updateExpExecButton(false)};
    const tdCb=el('td');tdCb.append(cb);
    const tdName=el('td');
    if(canApprove){
      const inp=el('input',null,'cell-in');
      inp.value=row.fragment_names||'';
      inp.oninput=()=>expPlan[idx].fragment_names=inp.value;
      tdName.append(inp);
    }else{
      tdName.textContent='(already complete)';tdName.className='msg';
    }
    const tdRm=el('td');
    const rmBtn=el('button','Remove','rm-btn');
    rmBtn.type='button';
    rmBtn.title='Remove this operation from the dry-run plan';
    rmBtn.onclick=()=>{expPlan.splice(idx,1);drawExportPlanTable()};
    tdRm.append(rmBtn);
    r.append(tdCb,idCell(row.cave_root_id),el('td',row.match_type),el('td',row.paired_skids,'id'),
             el('td',`${row.kept_nodes} / ${row.total_nodes}`),tdName,tdRm);
    et.append(r);
  });
  updateExpExecButton(false);
}

$('exp-select-all').onclick=()=>{expPlan.forEach(x=>{if(x.fragment_count>0)x.approve=true});drawExportPlanTable()};
$('exp-unselect-all').onclick=()=>{expPlan.forEach(x=>x.approve=false);drawExportPlanTable()};
$('exp-clear-btn').onclick=()=>{expPlan=[];drawExportPlanTable()};

function renderExportTables(d){
  const key=JSON.stringify([d.export_status,(d.export_plan||[]).length,(d.export_audit||[]).length,d.export_elapsed_sec]);
  if(key!==expRenderedKey){
    expRenderedKey=key;
    expPlan=(d.export_plan||[]).map(x=>({...x}));
    drawExportPlanTable();
  }
  const expBusy=(d.export_status==='loading'||d.export_status==='executing');
  updateExpExecButton(expBusy);

  if(d.export_audit&&d.export_audit.length){
    $('exp-results').classList.remove('hide');
    $('exp-audit-wrap').classList.remove('hide');
    const at=$('exp-audit-tbl'),ah=el('tr');
    ['CAVE Root ID','Status','Resulting CATMAID SKID(s)','Fragment Names','Nodes Added','Annotations','Details'].forEach(x=>ah.append(el('th',x)));
    at.replaceChildren(ah);
    d.export_audit.forEach(a=>{
      const r=el('tr');
      r.append(idCell(a.cave_root_id),el('td',a.status),el('td',a.resulting_skids,'id'),
               el('td',a.fragment_names,'msg'),el('td',String(a.nodes_added)),el('td',a.annotations,'msg'),el('td',a.details,'msg'));
      at.append(r);
    });
  }else{$('exp-audit-wrap').classList.add('hide')}
}

function renderChangelog(force){
  const sysFilter=$('cl-sys').value;
  const q=($('cl-search').value||'').trim().toLowerCase();
  const key=JSON.stringify([clEntries.length,clEntries[0]?clEntries[0].id:0,sysFilter,q]);
  if(!force&&key===clRenderedKey)return;
  clRenderedKey=key;

  $('cl-badge').textContent=String(clEntries.length);
  const caveCnt=clEntries.filter(x=>x.system==='CAVE').length;
  const cmCnt=clEntries.filter(x=>x.system==='CATMAID').length;
  const m=$('cl-metrics');m.replaceChildren();
  [['Total Recorded Changes',clEntries.length],['Changes in CAVE',caveCnt],['Changes in CATMAID',cmCnt]].forEach(([lbl,val])=>{
    const c=el('div',null,'metric');c.append(el('div',lbl,'hint'),el('div',String(val),'v'));m.append(c);
  });

  const filtered=clEntries.filter(x=>{
    if(sysFilter!=='ALL'&&x.system!==sysFilter)return false;
    if(!q)return true;
    const blob=[x.timestamp,x.system,x.project,x.target,x.action,x.before_ids,x.after_ids,x.operation_id,x.summary].join(' ').toLowerCase();
    return blob.includes(q);
  });

  const t=$('cl-tbl'),h=el('tr');
  ['Time (UTC)','Where','Project','Action','Before','After','Op ID','What Changed'].forEach(x=>h.append(el('th',x)));
  t.replaceChildren(h);
  if(!filtered.length){
    const r=el('tr'),c=el('td',clEntries.length?'No matching entries for current filter.':'No changes recorded yet.','empty');
    c.colSpan=8;r.append(c);t.append(r);return;
  }
  filtered.forEach(x=>{
    const r=el('tr');
    const tdSys=el('td');
    tdSys.append(el('span',x.system,'s '+(x.system==='CAVE'?'sys-cave':'sys-cm')));
    const tdDet=el('td',null,'msg');
    tdDet.append(el('span',x.summary+(x.target?` (${x.target})`:'')));
    const cb=el('button','Copy','copy');
    cb.onclick=()=>copyText(`[${x.timestamp}] ${x.system} | ${x.project} | ${x.action} | Before: ${x.before_ids} -> After: ${x.after_ids} | Op: ${x.operation_id} | ${x.summary}`,cb);
    tdDet.append(cb);
    r.append(el('td',x.timestamp,'time'),tdSys,el('td',x.project),el('td',x.action),
             idCell(x.before_ids),idCell(x.after_ids),el('td',x.operation_id||'-','id'),tdDet);
    t.append(r);
  });
}

$('cl-sys').onchange=()=>renderChangelog(true);
$('cl-search').oninput=()=>renderChangelog(true);
$('cl-copy-all').onclick=()=>{
  const lines=clEntries.map(x=>`[${x.timestamp}] ${x.system} | ${x.project} | ${x.action} | Before: ${x.before_ids} -> After: ${x.after_ids} | Op: ${x.operation_id} | ${x.summary}`);
  copyText(lines.join('\n')||'No changes recorded yet.',$('cl-copy-all'));
};

let cmPollTimer=null;
function scheduleCatmaidPoll(fast){
  if(cmPollTimer)clearTimeout(cmPollTimer);
  cmPollTimer=setTimeout(()=>drawCatmaid().catch(()=>{}),fast?1000:3000);
}

async function drawCatmaid(){
  const d=await api('/api/catmaid/state');cmCache=d;
  cmConfiguredSet=new Set(Object.keys(d.projects||{}));
  const sel=$('cm-proj');
  const allNames=Array.from(new Set([...Object.keys(d.sample_datastacks||{}),...Object.keys(d.projects||{})]));
  const opts=[...allNames,'+ Custom Project'];
  if(sel.options.length!==opts.length||[...sel.options].some((o,i)=>o.value!==opts[i])){
    const prev=sel.value;sel.replaceChildren();
    opts.forEach(n=>sel.append(new Option(n,n)));
    sel.value=allNames.includes(prev)?prev:(d.active_project&&allNames.includes(d.active_project)?d.active_project:opts[0]);
    fillProjectForm(sel.value,d);
  }else{
    updateActiveProjectBadge(sel.value,cmConfiguredSet.has(sel.value));
  }
  $('cm-status').textContent=d.progress||d.message||'';
  $('cm-plan-btn').disabled=(d.status==='loading'||d.status==='executing');
  $('cm-exec-btn').disabled=(d.status==='loading'||d.status==='executing');
  renderExportProgress(d);
  const expBusy=(d.export_status==='loading'||d.export_status==='executing');
  const cmBusy=(d.status==='loading'||d.status==='executing');
  $('exp-plan-btn').disabled=expBusy;
  clEntries=d.changelog||[];
  renderCatmaidTables(d);
  renderExportTables(d);
  renderChangelog(false);
  scheduleCatmaidPoll(expBusy||cmBusy);
}

$('cm-proj').onchange=()=>{if(cmCache){$('cm-setup-box').classList.add('hide');fillProjectForm($('cm-proj').value,cmCache)}};
$('cm-toggle-setup').onclick=()=>$('cm-setup-box').classList.toggle('hide');

$('cm-probe').onclick=cmSafe(async()=>{
  const pm=$('cm-probe-msg');pm.classList.remove('ok');
  pm.textContent='Verifying CATMAID and CAVE connections...';
  const res=await api('/api/catmaid/probe',{
    project_name:$('cm-name').value,
    cave_datastack:$('cm-ds').value,cave_server_address:$('cm-srv').value,
    catmaid_url:$('cm-url').value,catmaid_project_id:+$('cm-pid').value,catmaid_token:$('cm-tok').value,
    catmaid_http_user:$('cm-http-user').value,catmaid_http_password:$('cm-http-pass').value
  });
  $('cm-cave-res').value=(res.cave_resolution_nm||[]).join(',');
  const st=$('cm-stack');st.replaceChildren();
  const stacks=res.catmaid_stacks||[];
  if(stacks.length){
    stacks.forEach(s=>{
      const rTxt=s.resolution_nm?`${s.resolution_nm.join('x')} nm`:'enter resolution manually below';
      st.append(new Option(`${s.title} [ID ${s.stack_id}] (${rTxt})`,s.resolution_nm?s.resolution_nm.join(','):''));
    });
    if(stacks[0].resolution_nm){$('cm-res').value=stacks[0].resolution_nm.join(',')}
    const names=stacks.map(s=>`${s.title} (ID ${s.stack_id})`).join(', ');
    pm.textContent=`Connected to CATMAID & CAVE! Verified stack(s): ${names}. Confirm or enter CATMAID resolution (x,y,z nm) below and click Save Project Profile.`;
  }else{
    st.append(new Option('Connected - enter resolution manually below',''));
    pm.textContent='Connected to CATMAID & CAVE! Enter CATMAID resolution (x,y,z nm) below and click Save Project Profile.';
  }
  pm.classList.add('ok');
});
$('cm-stack').onchange=()=>{if($('cm-stack').value)$('cm-res').value=$('cm-stack').value};

$('cm-save-proj').onclick=cmSafe(async()=>{
  await api('/api/catmaid/save_project',{
    project_name:$('cm-name').value,cave_datastack:$('cm-ds').value,cave_server_address:$('cm-srv').value,
    cave_resolution_nm:$('cm-cave-res').value.split(',').map(Number),
    catmaid_url:$('cm-url').value,catmaid_project_id:+$('cm-pid').value,catmaid_token:$('cm-tok').value,
    catmaid_http_user:$('cm-http-user').value,catmaid_http_password:$('cm-http-pass').value,
    catmaid_resolution_nm:$('cm-res').value.split(',').map(Number),catmaid_coord_unit:$('cm-unit').value
  });
  $('cm-setup-box').classList.add('hide');
  $('cm-status').textContent='Project profile saved locally to .cave_catmaid_config.json.';
  $('cm-proj').replaceChildren();
  await drawCatmaid();
});

$('cm-plan-btn').onclick=cmSafe(async()=>{
  const proj=$('cm-proj').value;
  if(!proj||!cmConfiguredSet.has(proj))throw new Error('Complete and save the first-time CATMAID & resolution setup above first.');
  await api('/api/catmaid/plan',{
    project_name:proj,mode:$('cm-mode').value,query:$('cm-query').value,
    min_nodes:+$('cm-min-nodes').value||3,force_refresh:$('cm-refresh').checked
  });
  await drawCatmaid();
});

$('cm-exec-btn').onclick=cmSafe(async()=>{
  const nS=cmSplits.filter(x=>x.approve).length,nM=cmMerges.filter(x=>x.approve).length;
  if(!confirm(`Execute ${nS} split(s) and ${nM} merge(s) in CAVE? Real chunkedgraph edits will be made.`))return;
  await api('/api/catmaid/execute',{splits:cmSplits,merges:cmMerges});
  await drawCatmaid();
});

/* Export settings: show each default in its info tip, and start from the values last changed in this browser */
document.querySelectorAll('#sec-2-3 .grid-fields label').forEach(l=>{
  const c=l.querySelector('input,select');if(!c)return;
  const opt=c.options&&[...c.options].find(o=>o.defaultSelected),def=opt?opt.value:c.defaultValue;
  l.querySelector('.tip').dataset.tip+=` Default: ${opt?opt.text:def||'blank'}.`;
  if(!opt&&c.type!=='number')return;
  const key='catmaid.'+c.id;c.value=localStorage.getItem(key)||def;
  c.onchange=()=>{c.value=c.value||def;c.value===def?localStorage.removeItem(key):localStorage.setItem(key,c.value)};
});

$('exp-plan-btn').onclick=expSafe(async()=>{
  const proj=$('cm-proj').value;
  if(!proj||!cmConfiguredSet.has(proj))throw new Error('Complete and save the first-time CATMAID & resolution setup above first.');
  await api('/api/catmaid/export_plan',{
    project_name:proj,
    cave_roots:$('exp-roots').value,
    base_neuron_name:$('exp-name').value,
    skeletor_method:$('exp-method').value||'wavefront',
    min_twig_nm:$('exp-twig').value===''?1000:+$('exp-twig').value,
    tip_trim_nm:$('exp-tip').value===''?100:+$('exp-tip').value,
    resample_to_nm:+$('exp-resample').value||160,
    search_annotations:$('exp-search-ann').value,
    cut_buffer_nm:+$('exp-buffer').value||400,
    slice_step:+$('exp-slice-step').value||1
  });
  await drawCatmaid();
});

$('exp-exec-btn').onclick=expSafe(async()=>{
  const nE=expPlan.filter(x=>x.approve&&x.fragment_count>0).length;
  if(!nE)throw new Error('Approve at least one CAVE segment row first.');
  if(!confirm(`Upload approved CAVE skeleton fragments for ${nE} segment(s) into CATMAID?`))return;
  await api('/api/catmaid/export_execute',{
    plan:expPlan,
    target_annotations:$('exp-target-ann').value,
    auto_stitch:$('exp-stitch').checked
  });
  await drawCatmaid();
});

drawCatmaid().catch(()=>scheduleCatmaidPoll(false));

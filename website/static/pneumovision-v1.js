const $ = id => document.getElementById(id);
let modelLoadError=null, modelsLoading=true;
let models=[], chosenFile=null, previewURL=null, busy=false, results=[], failures=[], benchmarkSettings=null;
let accuracyRows=[];
const keys=['average_inference_latency_ms','p95_inference_latency_ms','throughput_images_per_second','peak_ram_mb','model_size_mb','parameters_millions','gflops_per_image'];
const headers=['Mean latency (ms/image)','P95 latency (ms/image)','Throughput (images/s)','Peak sampled RSS (MB)','Checkpoint size (MB)','Parameters (millions)','Estimated supported-operator GFLOPs/image'];
const accKeys=['dice','positive_dice','iou','pixel_recall','case_recall','specificity','f1'];
const accHeaders=['Overall Dice','Positive Dice','IoU','Pixel sensitivity','Case sensitivity','Specificity','Case F1'];
const gpuKeys=['average_power_w','energy_per_inference_j','peak_gpu_memory_gb'];
const modelFor=id=>models.find(m=>m.id===id);
const selected=()=>Array.from($('benchModels').querySelectorAll('input:checked')).map(c=>c.value);
const benchImage=()=>$('benchFile').files[0]||chosenFile;
const validFile=f=>f&&['image/png','image/jpeg'].includes(f.type)&&f.size>0&&f.size<=10*1024*1024;
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n}
function button(text,fn){const b=el('button','secondary',text);b.type='button';b.onclick=fn;return b}
function update(){updateBatch();const m=modelFor($('model').value);$('send').disabled=busy||!chosenFile||!m?.available;$('benchRun').disabled=busy||!validFile(benchImage())||!selected().length;const msg=modelsLoading?'Loading model inventory…':modelLoadError?modelLoadError:m&&!m.available?(m.reason||'Selected model is unavailable.'):!models.some(x=>x.available)?'No installed checkpoints found. Check the models folder.':'';$('modelHint').textContent=msg;$('modelHint').hidden=!msg;$('retryModels').hidden=!modelLoadError;$('benchHint').textContent=`${selected().length} model(s) selected`;$('benchFileHint').textContent=$('benchFile').files[0]?'Using selected benchmark image':chosenFile?'Using current radiograph attachment':'Choose a de-identified PNG or JPEG.';for(const id of ['model','attach','remove','clear','benchFile','warmup','runs','selectAll','selectNone'])$(id).disabled=busy;$('model').disabled=busy||modelsLoading||!models.some(x=>x.available);for(const c of $('benchModels').querySelectorAll('input'))c.disabled=busy||!modelFor(c.value)?.available;}
async function loadModels(){
  modelsLoading=true;modelLoadError=null;update();
  try{
    const r=await fetch('/api/models',{cache:'no-store'});if(!r.ok)throw Error(`Model inventory request failed (HTTP ${r.status})`);
    const d=await r.json();if(!Array.isArray(d.models)||!d.environment)throw Error('Unexpected backend response. Restart with the latest app.py.');
    models=d.models; $('model').replaceChildren();$('benchModels').replaceChildren();
    $('hardware').textContent=`${d.environment.device.toUpperCase()} · ${d.environment.hardware}`;
    $('deviceNote').textContent=d.environment.device.startsWith('cuda')?'CUDA active · CPU process RAM is still measured; GPU telemetry is optional.':'CPU active · all seven primary metrics are supported when profiling succeeds. GPU telemetry is optional.';
    for(const m of models){const o=el('option','',m.name+(m.available?'':' — unavailable'));o.value=m.id;o.disabled=!m.available;$('model').append(o);const label=el('label','model-option'+(m.available?'':' unavailable'));const c=el('input');c.type='checkbox';c.value=m.id;c.checked=m.available;c.disabled=!m.available;c.onchange=update;label.append(c,el('span','',m.name+(m.available?'':' — unavailable')));$('benchModels').append(label)}
    const first=models.find(m=>m.available);if(first)$('model').value=first.id;else $('model').prepend(el('option','','No models installed'));
  }catch(e){models=[];$('model').replaceChildren(el('option','','Unable to load models'));$('benchModels').replaceChildren();modelLoadError=`${e.message}. Check the VS Code server terminal or retry.`;$('hardware').textContent='Backend unavailable';$('deviceNote').textContent='Inference device could not be detected.';}
  finally{modelsLoading=false;populateBatchModels();update()}
}
$('retryModels').onclick=loadModels;
function page(name){for(const id of ['review','batch','research'])$(id).hidden=id!==name;document.querySelectorAll('.tab').forEach(b=>{const active=b.dataset.page===name;b.classList.toggle('active',active);b.setAttribute('aria-selected',String(active))});window.scrollTo({top:0})}
for(const b of document.querySelectorAll('.tab'))b.onclick=()=>page(b.dataset.page);
function setFile(f){if(busy)return;if(f&&!validFile(f)){alert('Choose a PNG or JPEG image no larger than 10 MB.');return}if(previewURL)URL.revokeObjectURL(previewURL);chosenFile=f||null;previewURL=f?URL.createObjectURL(f):null;$('attachment').hidden=!f;if(f){$('preview').src=previewURL;$('fileName').textContent=f.name}else{$('preview').removeAttribute('src');$('file').value=''}update()}
$('attach').onclick=()=>$('file').click();$('file').onchange=e=>setFile(e.target.files[0]);$('remove').onclick=()=>setFile(null);$('model').onchange=update;$('benchFile').onchange=update;
for(const e of ['dragover','dragenter'])$('dropArea').addEventListener(e,event=>{event.preventDefault();$('dropArea').classList.add('drag')});$('dropArea').addEventListener('dragleave',()=>$('dropArea').classList.remove('drag'));$('dropArea').addEventListener('drop',e=>{e.preventDefault();$('dropArea').classList.remove('drag');setFile(e.dataTransfer.files[0])});
$('clear').onclick=()=>{if(busy)return;setFile(null);$('reviewResult').replaceChildren(makeWelcome());$('clear').hidden=true};
function makeWelcome(){const w=el('div','empty');w.append(el('div','empty-icon','⌗'),el('h2','','Start with a radiograph'),el('p','','Attach a de-identified chest X-ray and choose a segmentation model.'));return w}
function download(name,data,mime){const a=el('a'),url=URL.createObjectURL(new Blob([data],{type:mime}));a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),2000)}
function saveImage(name,url){const a=el('a');a.href=url;a.download=name;a.click()}
async function saveComposite(original,overlay,opacity){try{const a=new Image(),b=new Image();a.src=original;b.src=overlay;await Promise.all([a.decode(),b.decode()]);const c=document.createElement('canvas');c.width=a.naturalWidth;c.height=a.naturalHeight;const ctx=c.getContext('2d');ctx.drawImage(a,0,0);ctx.globalAlpha=opacity/100;ctx.drawImage(b,0,0);c.toBlob(blob=>{if(blob){const url=URL.createObjectURL(blob);saveImage('pneumovision-overlay.png',url);setTimeout(()=>URL.revokeObjectURL(url),2000)}},'image/png')}catch{alert('Unable to export image.')}}
async function request(url,form){const r=await fetch(url,{method:'POST',body:form});const d=await r.json();if(!r.ok)throw Error(typeof d.detail==='string'?d.detail:'Request failed');return d}
function viewer(original,overlay,caption){const d=el('figure','viewer'),f=el('div','imageframe'),im=el('img');im.src=original;im.alt=caption;f.append(im);let layer=null;if(overlay){layer=el('img');layer.src=overlay;layer.alt='Predicted mask overlay';layer.style.opacity='.55';f.append(layer)}d.append(f,el('figcaption','',caption));return {d,im,layer}}
function measure(label,value,description){const n=el('div','measure');n.append(el('small','',label),el('strong','',value),el('small','',description));return n}
function renderResult(d){const m=d.measurement, r=el('article','result'),top=el('div','result-top'),heading=el('div');heading.append(el('h2','','Segmentation result'),el('p','muted',d.model));top.append(heading,el('span','finding'+(m.predicted_lesion?' positive':''),m.predicted_lesion?'Predicted lesion present':'No lesion predicted'));r.append(top);const grid=el('div','viewergrid'),a=viewer(d.images.original,null,'Original radiograph'),b=viewer(d.images.original,d.images.overlay,'Predicted region');grid.append(a.d,b.d);r.append(grid);const controls=el('div','controls'),opacity=el('input');opacity.type='range';opacity.min=0;opacity.max=100;opacity.value=55;opacity.setAttribute('aria-label','Overlay opacity');opacity.oninput=()=>b.layer.style.opacity=opacity.value/100;const toggle=button('Show mask',()=>{const on=toggle.textContent==='Show mask';b.im.src=on?d.images.mask:d.images.original;b.layer.hidden=on;toggle.textContent=on?'Show overlay':'Show mask'});controls.append(el('span','','Overlay opacity'),opacity,toggle);r.append(controls);const assessment=el('div','assessment');assessment.append(measure('Predicted image area',`${m.image_area_percent.toFixed(2)}%`,'Percentage of the model mask occupied by the predicted lesion.'));if(m.lung_wise_ratio){for(const side of ['left','right']){const value=m.lung_wise_ratio[side];assessment.append(measure(`${side==='left'?'Left':'Right'} lung area ratio`,value==null?'Not available':`${value.toFixed(2)}%`,'Experimental image measurement, not clinical severity.'))}}else {const v=m.legacy_area_estimate_percent;assessment.append(measure('Experimental severity estimate',Number.isFinite(v)?`${v.toFixed(2)}%`:'Not available','Area proxy only: assumes lung area equals 40% of the image. Not a measured lung ratio or clinical severity.'));} r.append(assessment);r.append(el('p','note',m.predicted_lesion?'The highlighted region is a model prediction, not a confirmed finding. Clinical interpretation requires a qualified professional.':'No region was predicted. This does not rule out pneumothorax. Clinical interpretation requires a qualified professional.'));const actions=el('div','actions');actions.append(button('Download overlay',()=>saveComposite(d.images.original,d.images.overlay,Number(opacity.value))),button('Download mask',()=>saveImage('pneumovision-mask.png',d.images.mask)));r.append(actions);$('reviewResult').replaceChildren(r);$('clear').hidden=false}
$('composer').onsubmit=async e=>{e.preventDefault();const id=$('model').value;if(busy||!chosenFile||!modelFor(id)?.available)return;busy=true;update();$('reviewResult').replaceChildren(el('div','pending','Analyzing radiograph…'));const f=new FormData();f.append('file',chosenFile);f.append('model_id',id);try{renderResult(await request('/api/analyze',f))}catch(err){$('reviewResult').replaceChildren(el('div','error',err.message));$('clear').hidden=false}finally{busy=false;update()}};
$('selectAll').onclick=()=>{for(const c of $('benchModels').querySelectorAll('input'))if(!c.disabled)c.checked=true;update()};$('selectNone').onclick=()=>{for(const c of $('benchModels').querySelectorAll('input'))c.checked=false;update()};
function renderTable(){
  const body=$('benchmarkRows'), gpu=$('gpuRows');body.replaceChildren();gpu.replaceChildren();
  for(const id of benchmarkSettings?.model_ids||[]){
    const d=results.find(x=>x.model_id===id),failure=failures.find(x=>x.model_id===id);
    for(const [target,cols] of [[body,keys],[gpu,gpuKeys]]){
      const tr=el('tr');tr.append(el('td','',modelFor(id)?.name||id));
      if(d){for(const k of cols){const v=d[k],cell=el('td',v==null?'na':'',v==null?'N/A':Number(v).toFixed(k==='energy_per_inference_j'?3:2));if(v==null)cell.title=k==='gflops_per_image'?(d.flops_method||'Profiler unavailable'):k==='peak_ram_mb'?'Memory sampling unavailable':d.power_note||'Unavailable';tr.append(cell)}}
      else{const cell=el('td',failure?'failure':'na',failure?`Failed: ${failure.error}`:'Awaiting measurement');cell.colSpan=cols.length;tr.append(cell)}target.append(tr);
    }
  }
  $('exportCsv').disabled=busy||!results.length;$('exportJson').disabled=busy||!results.length;
  const notes=[...new Set(results.map(d=>d.power_note).filter(Boolean))];if(notes.length)$('powerNote').textContent=notes.join(' · ');
  renderPlot();
}
async function loadAccuracy(){
  try{const r=await fetch('/api/reported-accuracy',{cache:'no-store'});if(!r.ok)throw Error(`HTTP ${r.status}`);const d=await r.json();accuracyRows=d.rows;if(!Array.isArray(accuracyRows))throw Error('Invalid accuracy response');const body=$('accuracyRows');body.replaceChildren();for(const a of accuracyRows){const tr=el('tr');const model=el('td','',a.model);model.title=`Seed ${a.seed} · ${a.source||'No supplied test file'}`;tr.append(model);for(const k of accKeys){const v=a.metrics[k],mean=a.paper_mean_fallback?.[k];const fallback=v==null&&Number.isFinite(mean);const cell=el('td',v==null&&!fallback?'na':'',fallback?Number(mean).toFixed(4)+'*':v==null?'N/A':Number(v).toFixed(4));if(fallback)cell.title='Three-seed manuscript test mean (42, 123, 2026); not individual checkpoint accuracy';tr.append(cell)}body.append(tr)}$('exportAccuracy').disabled=!accuracyRows.length;renderPlot();}
  catch(e){$('accuracyRows').replaceChildren();const tr=el('tr'),td=el('td','failure',`Unable to load reported results: ${e.message}`);td.colSpan=8;tr.append(td);$('accuracyRows').append(tr)}
}
function svgNode(tag,attrs,text){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs||{}))n.setAttribute(k,String(v));if(text!==undefined)n.textContent=text;return n}
function renderPlot(){
  const container=$('tradeoff'),legend=$('plotLegend');container.replaceChildren();legend.replaceChildren();
  const points=results.filter(d=>d.matches_reported_checkpoint&&Number.isFinite(d.average_inference_latency_ms)).map(d=>({d,a:accuracyRows.find(a=>a.model_id===d.model_id)})).filter(p=>Number.isFinite(p.a?.metrics.positive_dice));
  if(!points.length){container.append(el('p','empty-cell','No matched latency and positive Dice values yet.'));return}
  const W=760,H=320,L=72,R=28,T=25,B=58,maxX=Math.max(...points.map(p=>p.d.average_inference_latency_ms))*1.12||1;const x=v=>L+v/maxX*(W-L-R),y=v=>T+(1-v)*(H-T-B);
  const svg=svgNode('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':'Positive-case Dice plotted against mean inference latency'});
  for(let i=0;i<=5;i++){const v=i/5;svg.append(svgNode('line',{x1:L,y1:y(v),x2:W-R,y2:y(v),class:'plot-grid'}),svgNode('text',{x:L-10,y:y(v)+4,'text-anchor':'end',class:'plot-text'},v.toFixed(1)));const vx=maxX*v;svg.append(svgNode('text',{x:x(vx),y:H-B+21,'text-anchor':'middle',class:'plot-text'},vx.toFixed(maxX<10?1:0)))}
  svg.append(svgNode('path',{d:`M${L} ${T} V${H-B} H${W-R}`,class:'plot-axis'}),svgNode('text',{x:(W+L-R)/2,y:H-8,'text-anchor':'middle',class:'plot-text'},'Mean inference latency (ms/image)'),svgNode('text',{x:17,y:H/2,transform:`rotate(-90 17 ${H/2})`,'text-anchor':'middle',class:'plot-text'},'Positive-case Dice'));
  points.forEach((p,i)=>{const v=p.a.metrics.positive_dice,xx=x(p.d.average_inference_latency_ms),yy=y(v);const g=svgNode('g',{});g.append(svgNode('title',{},`${p.d.model}: ${p.d.average_inference_latency_ms.toFixed(2)} ms, Dice ${v.toFixed(4)}`),svgNode('circle',{cx:xx,cy:yy,r:10,class:'plot-dot'}),svgNode('text',{x:xx,y:yy+3.5,'text-anchor':'middle',class:'plot-number'},String(i+1)));svg.append(g);legend.append(el('span','',`${i+1}. ${p.d.model}`))});container.append(svg);
}
$('benchForm').onsubmit=async e=>{e.preventDefault();const file=benchImage(),ids=selected();if(busy||!validFile(file)||!ids.length)return;busy=true;results=[];failures=[];benchmarkSettings={model_ids:ids,warmup:Number($('warmup').value),runs:Number($('runs').value),batch_size:1,started_at:new Date().toISOString()};update();renderTable();for(let i=0;i<ids.length;i++){const id=ids[i];$('benchProgress').textContent=`Running ${i+1} of ${ids.length}: ${modelFor(id).name}…`;const f=new FormData();f.append('file',file);f.append('model_id',id);f.append('warmup',String(benchmarkSettings.warmup));f.append('runs',String(benchmarkSettings.runs));try{results.push(await request('/api/benchmark',f))}catch(err){failures.push({model_id:id,error:err.message})}renderTable()}busy=false;update();renderTable();$('benchProgress').textContent=`Completed ${results.length}/${ids.length} models${failures.length?` · ${failures.length} failed`:''}.`};
const csvCell=v=>'"'+String(v??'N/A').replaceAll('"','""')+'"';
$('exportCsv').onclick=()=>{const h=['Model',...headers,'Checkpoint','Operating point','Device','Hardware','Warm-up runs','Measured runs','Input width','Input height','Input SHA-256','RAM method','FLOPs method','Matches supplied results', 'Optional GPU power (W)','Optional GPU energy (J/image)','Optional GPU VRAM (GB)','Power method'];const rows=results.map(d=>[d.model,...keys.map(k=>d[k]),d.checkpoint,d.operating_point,d.environment.device,d.environment.hardware,d.warmup,d.runs,d.input?.width,d.input?.height,d.input?.sha256,d.ram_method,d.flops_method,d.matches_reported_checkpoint,...gpuKeys.map(k=>d[k]),d.power_method]);download('pneumovision-comparison.csv',[h,...rows].map(r=>r.map(csvCell).join(',')).join('\n'),'text/csv')};
$('exportAccuracy').onclick=()=>{const h=['Model','Seed',...accHeaders,'Test images','Operating point','Source'];const rows=accuracyRows.map(a=>[a.model,a.seed,...accKeys.map(k=>a.metrics[k]??(Number.isFinite(a.paper_mean_fallback?.[k])?Number(a.paper_mean_fallback[k]).toFixed(4)+'*':null)),a.test_images,a.operating_point,a.source]);download('pneumovision-reported-accuracy.csv',[h,...rows].map(r=>r.map(csvCell).join(',')).join('\n'),'text/csv')};
$('exportJson').onclick=()=>download('pneumovision-benchmark.json',JSON.stringify({settings:benchmarkSettings,results,failures,reported_accuracy:accuracyRows},null,2),'application/json');
let batchBlob=null;
function populateBatchModels(){
  const select=$('batchModel'), previous=select.value;
  select.replaceChildren();
  for(const m of models){const o=el('option','',m.name+(m.available?'':' — unavailable'));o.value=m.id;o.disabled=!m.available;select.append(o)}
  const first=models.find(m=>m.available);
  if(first)select.value=modelFor(previous)?.available?previous:first.id;
  else select.replaceChildren(el('option','','No models available'));
}
function updateBatch(){
  const f=$('batchFile').files[0], valid=f&&/\.zip$/i.test(f.name)&&f.size>0&&f.size<=100*1024*1024;
  $('batchFile').disabled=busy;$('batchModel').disabled=busy||modelsLoading||!models.some(m=>m.available);
  $('batchRun').disabled=busy||!valid||!modelFor($('batchModel').value)?.available;
  $('batchDownload').disabled=!batchBlob||busy;
  $('batchHint').textContent=modelLoadError||(!models.some(m=>m.available)?'No available models. Check the model inventory.':f&&!valid?'Choose a nonempty ZIP no larger than 100 MiB.':f?f.name:'Select a ZIP and model.');
}
$('batchFile').onchange=updateBatch;$('batchModel').onchange=updateBatch;
$('batchDownload').onclick=()=>{if(batchBlob)download('pneumovision-batch-results.zip',batchBlob,'application/zip')};
$('batchForm').onsubmit=async e=>{
  e.preventDefault();if(busy||$('batchRun').disabled)return;
  busy=true;batchBlob=null;update();$('batchSummary').hidden=true;$('batchSummary').replaceChildren();
  $('batchStatus').className='pending';$('batchStatus').textContent='Processing images sequentially. Keep this page and the server running.';
  const form=new FormData();form.append('file',$('batchFile').files[0]);form.append('model_id',$('batchModel').value);
  try{
    const response=await fetch('/api/batch',{method:'POST',body:form});
    if(!response.ok){let message=`Batch request failed (HTTP ${response.status})`;try{const d=await response.json();if(typeof d.detail==='string')message=d.detail}catch{}throw Error(message)}
    if(!response.headers.get('content-type')?.includes('application/zip'))throw Error('Unexpected server response. Restart with the latest app.py.');
    batchBlob=await response.blob();
    const total=Number(response.headers.get('X-Batch-Total')),ok=Number(response.headers.get('X-Batch-Succeeded')),positive=Number(response.headers.get('X-Batch-Predicted-Positive'));
    $('batchSummary').append(measure('Images submitted',String(total),'PNG/JPEG members'),measure('Processed',String(ok),'Successful predictions'),measure('Failed',String(total-ok),'Details in results.csv'),measure('Predicted lesion present',String(positive),'Model output, not confirmed diagnoses'));
    $('batchSummary').hidden=false;$('batchStatus').className='muted';$('batchStatus').textContent=`Completed ${ok} of ${total} images. Download the ZIP for individual results.`;
  }catch(err){$('batchStatus').className='error';$('batchStatus').textContent=err.message;}
  finally{busy=false;update()}
};
loadModels();loadAccuracy();

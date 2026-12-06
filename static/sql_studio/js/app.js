const $ = (id) => document.getElementById(id);
let objects = [], selectedObject = null, currentPage = 1, totalPages = 1;
let activeDomain = '', selectedIndicator = null, indicatorTimer = null;

async function loadObjects(){
  const list=$('object-list'); list.innerHTML='<div class="loading">Loading database objects…</div>';
  try{
    const res=await fetch('/api/objects'); const data=await res.json();
    if(!data.success) throw new Error(data.error);
    objects=data.objects; $('object-count').textContent=objects.length;
    const tables=objects.filter(x=>x.type==='table'), views=objects.filter(x=>x.type==='view');
    $('stat-tables').textContent=tables.length; $('stat-views').textContent=views.length;
    $('stat-records').textContent=objects.reduce((s,x)=>s+x.rows,0).toLocaleString();
    renderObjects();
  }catch(e){list.innerHTML=`<div class="loading">Could not load database: ${escapeHtml(e.message)}</div>`;}
}
function renderObjects(){
  const q=$('object-search').value.toLowerCase(); const filtered=objects.filter(x=>x.name.toLowerCase().includes(q));
  $('object-list').innerHTML=filtered.map(x=>`<button class="object-item ${selectedObject===x.name?'active':''}" data-name="${escapeAttr(x.name)}"><span class="object-left"><span class="object-icon">${x.type==='view'?'◈':'▤'}</span>${escapeHtml(x.name)}</span><span class="object-count">${x.rows.toLocaleString()}</span></button>`).join('') || '<div class="loading">No matching objects.</div>';
  document.querySelectorAll('.object-item').forEach(b=>b.addEventListener('click',()=>selectObject(b.dataset.name)));
}
async function selectObject(name,page=1){
  selectedObject=name; currentPage=page; renderObjects();
  $('indicator-panel').classList.add('hidden'); $('detail-panel').classList.remove('hidden');
  $('object-title').textContent=name; $('object-meta').textContent='Loading table information…';
  try{
    const res=await fetch(`/api/object/${encodeURIComponent(name)}?page=${page}`); const data=await res.json();
    if(!data.success) throw new Error(data.error);
    totalPages=Math.max(1,Math.ceil(data.total_rows/data.page_size));
    $('object-type').textContent=data.type==='view'?'DATABASE VIEW':'DATABASE TABLE';
    $('object-meta').textContent=`${data.total_rows.toLocaleString()} records · ${data.columns.length} columns`;
    $('result-summary').textContent=`Showing ${data.rows.length} of ${data.total_rows.toLocaleString()} records`;
    $('page-label').textContent=`Page ${data.page} of ${totalPages}`;
    $('prev-page').disabled=data.page<=1; $('next-page').disabled=data.page>=totalPages;
    const thead=$('data-table').querySelector('thead'), tbody=$('data-table').querySelector('tbody');
    thead.innerHTML=`<tr>${data.columns.map(c=>`<th>${escapeHtml(c.name)}</th>`).join('')}</tr>`;
    tbody.innerHTML=data.rows.length?data.rows.map(row=>`<tr>${data.columns.map(c=>`<td>${formatCell(row[c.name])}</td>`).join('')}</tr>`).join(''):`<tr><td class="empty" colspan="${Math.max(1,data.columns.length)}">This object has no records.</td></tr>`;
    $('structure-table').querySelector('tbody').innerHTML=data.columns.map(c=>`<tr><td>${escapeHtml(c.name)}</td><td>${escapeHtml(c.type)}</td><td>${c.primary_key?'PRIMARY KEY':'—'}</td></tr>`).join('');
    showTab('data');
  }catch(e){$('object-meta').textContent=`Error: ${e.message}`;}
}
async function loadDomains(){
  try{
    const r=await fetch('/api/domains'),d=await r.json(); if(!d.success)throw new Error(d.error);
    $('domain-filters').innerHTML=`<button class="domain-chip ${activeDomain===''?'active':''}" data-domain="">All domains <b>${d.domains.reduce((a,x)=>a+x.indicator_count,0)}</b></button>`+d.domains.map(x=>`<button class="domain-chip ${activeDomain===x.domain?'active':''}" data-domain="${escapeAttr(x.domain)}">${escapeHtml(x.domain)} <b>${x.indicator_count}</b></button>`).join('');
    document.querySelectorAll('.domain-chip').forEach(b=>b.addEventListener('click',()=>{activeDomain=b.dataset.domain;loadDomains();loadIndicators();}));
  }catch(e){$('domain-filters').innerHTML=`<div class="loading">${escapeHtml(e.message)}</div>`;}
}
async function loadIndicators(){
  const list=$('indicator-list'); list.innerHTML='<div class="loading">Loading indicators…</div>';
  const params=new URLSearchParams(); if(activeDomain)params.set('domain',activeDomain); const q=$('indicator-search').value.trim();if(q)params.set('search',q);
  try{
    const r=await fetch('/api/indicators?'+params.toString()),d=await r.json();if(!d.success)throw new Error(d.error);
    $('indicator-count').textContent=d.count;
    list.innerHTML=d.indicators.map(x=>`<button class="indicator-item ${selectedIndicator===x.indicator_id?'active':''}" data-id="${x.indicator_id}"><span class="indicator-name">${escapeHtml(x.indicator_name)}</span><span class="indicator-sub"><span>${escapeHtml(x.domain||'Unclassified')}</span><span>${x.observation_count} obs.</span></span></button>`).join('')||'<div class="loading">No indicators found.</div>';
    document.querySelectorAll('.indicator-item').forEach(b=>b.addEventListener('click',()=>selectIndicator(Number(b.dataset.id))));
  }catch(e){list.innerHTML=`<div class="loading">${escapeHtml(e.message)}</div>`;}
}
async function selectIndicator(id){
  selectedIndicator=id; renderIndicatorActive(); $('detail-panel').classList.add('hidden');$('indicator-panel').classList.remove('hidden');
  $('indicator-title').textContent='Loading indicator…';$('indicator-meta').textContent='';
  try{
    const r=await fetch(`/api/indicator/${id}`),d=await r.json();if(!d.success)throw new Error(d.error);
    const i=d.indicator;$('indicator-title').textContent=i.indicator_name;$('indicator-domain').textContent=(i.domain||'DEVELOPMENT')+' INDICATOR';
    $('indicator-meta').textContent=`${i.unit||'Unit not specified'} · ${i.frequency||'Frequency not specified'} · ${d.observations.length} observations`;
    $('indicator-stats').innerHTML=`<div><span>DOMAIN</span><strong>${escapeHtml(i.domain||'—')}</strong></div><div><span>UNIT</span><strong>${escapeHtml(i.unit||'—')}</strong></div><div><span>OBSERVATIONS</span><strong>${d.observations.length}</strong></div><div><span>PERIOD</span><strong>${periodLabel(d.observations)}</strong></div>`;
    $('indicator-result-summary').textContent=`${d.observations.length.toLocaleString()} recorded observations`;
    const cols=[['observation_date','Date'],['value','Value'],['original_value','Original value'],['source_file','Source file'],['source_sheet','Source sheet']];
    $('indicator-data-table').querySelector('thead').innerHTML=`<tr>${cols.map(c=>`<th>${c[1]}</th>`).join('')}</tr>`;
    $('indicator-data-table').querySelector('tbody').innerHTML=d.observations.length?d.observations.map(o=>`<tr>${cols.map(c=>`<td>${formatCell(o[c[0]])}</td>`).join('')}</tr>`).join(''):'<tr><td class="empty" colspan="5">No observations are linked to this indicator.</td></tr>';
  }catch(e){$('indicator-meta').textContent=`Error: ${e.message}`;}
  renderIndicatorActive();
}
function periodLabel(rows){if(!rows.length)return '—';const years=rows.map(x=>String(x.observation_date||'')).filter(Boolean).sort();return years.length?`${years[0]} – ${years[years.length-1]}`:'—';}
function renderIndicatorActive(){document.querySelectorAll('.indicator-item').forEach(b=>b.classList.toggle('active',Number(b.dataset.id)===selectedIndicator));}
function showTab(tab){document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('active',b.dataset.tab===tab));$('data-tab').classList.toggle('hidden',tab!=='data');$('structure-tab').classList.toggle('hidden',tab!=='structure');}
function formatCell(v){if(v===null||v===undefined||v==='')return '<span class="null-value">—</span>';return escapeHtml(String(v));}
function escapeHtml(v){return String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function escapeAttr(v){return escapeHtml(v);}
$('object-search').addEventListener('input',renderObjects);
$('indicator-search').addEventListener('input',()=>{clearTimeout(indicatorTimer);indicatorTimer=setTimeout(loadIndicators,220);});
document.querySelectorAll('.tab').forEach(b=>b.addEventListener('click',()=>showTab(b.dataset.tab)));
$('refresh-btn').addEventListener('click',()=>selectedObject&&selectObject(selectedObject,currentPage));
$('prev-page').addEventListener('click',()=>selectedObject&&currentPage>1&&selectObject(selectedObject,currentPage-1));
$('next-page').addEventListener('click',()=>selectedObject&&currentPage<totalPages&&selectObject(selectedObject,currentPage+1));
loadObjects();loadDomains();loadIndicators();


// SQL Editor and curated 30-query library
let sqlQueries = [];
let libraryLanguage = 'en';
let lastQueryResult = null;
const sqlEditor = document.getElementById('sql-editor');
function showQueryMessage(message, kind='info') {
  const box=document.getElementById('query-message'); box.textContent=message; box.className=`query-message ${kind}`;
}
function renderQueryLibrary(){
  const term=(document.getElementById('library-search').value||'').toLowerCase();
  const category=document.getElementById('library-category').value;
  const list=sqlQueries.filter(q=>(!category||q.category===category)&&(!term||`${q.title} ${q.title_ar} ${q.description} ${q.description_ar} ${q.sql} ${q.category}`.toLowerCase().includes(term)));
  const host=document.getElementById('query-library-list');
  host.innerHTML=list.length?list.map(q=>{
    const title=libraryLanguage==='ar'?(q.title_ar||q.title):q.title;
    const description=libraryLanguage==='ar'?(q.description_ar||q.description):q.description;
    return `<button class="query-card" data-query-id="${q.id}"><span class="query-card-top"><b>${q.id}</b><small>${escapeHtml(q.category)}</small></span><strong>${escapeHtml(title)}</strong><span>${escapeHtml(description)}</span></button>`;
  }).join(''):'<div class="loading">No matching queries.</div>';
  host.querySelectorAll('[data-query-id]').forEach(btn=>btn.addEventListener('click',()=>{const q=sqlQueries.find(x=>x.id===btn.dataset.queryId);if(q){sqlEditor.value=q.sql;const title=libraryLanguage==='ar'?(q.title_ar||q.title):q.title;const desc=libraryLanguage==='ar'?(q.description_ar||q.description):q.description;showQueryMessage(`${title}: ${desc}`,'info');sqlEditor.focus();}}));
}

async function loadQueryLibrary(){
  try{const r=await fetch('/api/sql-library');const d=await r.json();if(!d.success)throw new Error(d.error||'Could not load library');sqlQueries=d.queries||[];document.getElementById('library-count').textContent=sqlQueries.length;const cats=[...new Set(sqlQueries.map(q=>q.category))];document.getElementById('library-category').innerHTML='<option value="">All categories</option>'+cats.map(c=>`<option value="${escapeAttr(c)}">${escapeHtml(c)}</option>`).join('');renderQueryLibrary();}
  catch(e){document.getElementById('query-library-list').textContent=`Library error: ${e.message}`;}
}
function renderQueryResults(data){
  const table=document.getElementById('query-result-table');
  table.querySelector('thead').innerHTML=`<tr><th class="row-number-heading">#</th>${data.columns.map(c=>`<th>${escapeHtml(c)}</th>`).join('')}</tr>`;
  table.querySelector('tbody').innerHTML=data.rows.length?data.rows.map((row,index)=>`<tr><td class="row-number">${index+1}</td>${data.columns.map(c=>`<td title="${escapeAttr(row[c]??'')}">${formatCell(row[c])}</td>`).join('')}</tr>`).join(''):`<tr><td class="empty" colspan="${Math.max(data.columns.length+1,1)}">Query executed successfully. No rows returned.</td></tr>`;
  document.getElementById('query-result-foot').textContent=`${data.row_count} row(s) returned · ${data.columns.length} column(s) · ${data.execution_ms} ms${data.truncated?' · Results limited to first '+data.max_rows+' rows':''}`;
  const explanation=document.getElementById('query-explanation');
  const explanationText=document.getElementById('query-explanation-text');
  if(explanation && explanationText){
    explanation.hidden=false;
    explanationText.textContent=data.explanation_ar || `تم تنفيذ الاستعلام بنجاح. يعرض الجدول ${data.row_count} صفًا و${data.columns.length} أعمدة من قاعدة بيانات EDIP.`;
    explanationText.setAttribute('dir','rtl');
  }
  document.getElementById('sql-messages-content').textContent=
    `Command: ${data.statement_type || 'Read query'}\nStatus: Completed successfully\nRows returned: ${data.row_count}\nColumns returned: ${data.columns.length}\nExecution time: ${data.execution_ms} ms\nConnection: EDIP SQLite · Read-only${data.truncated?'\nNote: Output was limited to '+data.max_rows+' rows.':''}`;
  showOutputTab('results');
}
function showOutputTab(tab){
  document.querySelectorAll('.sql-result-tab').forEach(b=>b.classList.toggle('active',b.dataset.outputTab===tab));
  document.getElementById('sql-results-pane').classList.toggle('hidden',tab!=='results');
  document.getElementById('sql-messages-pane').classList.toggle('hidden',tab!=='messages');
}

async function runSqlQuery(){
  const sql=sqlEditor.value.trim();if(!sql){showQueryMessage('Write or choose a SQL query first.','error');return;}
  const run=document.getElementById('run-sql');run.disabled=true;run.textContent='Running…';document.getElementById('query-status').textContent='Executing';document.getElementById('export-query-csv').disabled=true;
  document.getElementById('query-result-table').querySelector('thead').innerHTML='';document.getElementById('query-result-table').querySelector('tbody').innerHTML='';document.getElementById('query-result-foot').textContent='';
  const explanation=document.getElementById('query-explanation');if(explanation)explanation.hidden=true;
  try{const r=await fetch('/api/sql/execute',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sql})});const d=await r.json();if(!r.ok||!d.success)throw new Error(d.error||'Query failed');lastQueryResult=d;renderQueryResults(d);showQueryMessage('Query executed successfully.','success');document.getElementById('query-status').textContent='Success';document.getElementById('export-query-csv').disabled=d.columns.length===0;}
  catch(e){lastQueryResult=null;showQueryMessage(e.message,'error');document.getElementById('query-status').textContent='Error';document.getElementById('sql-messages-content').textContent='Execution failed.\\n'+e.message;showOutputTab('messages');}
  finally{run.disabled=false;run.textContent='▶ Run query';}
}
function exportQueryCsv(){if(!lastQueryResult)return;const cols=lastQueryResult.columns;const quote=v=>'"'+String(v??'').replace(/"/g,'""')+'"';const lines=[cols.map(quote).join(','),...lastQueryResult.rows.map(row=>cols.map(c=>quote(row[c])).join(','))];const blob=new Blob(['\\ufeff'+lines.join('\\r\
')],{type:'text/csv;charset=utf-8;'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='edip_sql_query_results.csv';a.click();URL.revokeObjectURL(url);}
document.getElementById('run-sql').addEventListener('click',runSqlQuery);
document.getElementById('clear-sql').addEventListener('click',()=>{sqlEditor.value='';showQueryMessage('Editor cleared.','info');});
document.getElementById('library-search').addEventListener('input',renderQueryLibrary);
document.getElementById('library-category').addEventListener('change',renderQueryLibrary);
document.getElementById('export-query-csv').addEventListener('click',exportQueryCsv);
document.querySelectorAll('.sql-result-tab').forEach(btn=>btn.addEventListener('click',()=>showOutputTab(btn.dataset.outputTab)));
sqlEditor.addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter'){e.preventDefault();runSqlQuery();}});
loadQueryLibrary();

document.querySelectorAll('.language-switch [data-lang]').forEach(btn=>btn.addEventListener('click',()=>{libraryLanguage=btn.dataset.lang;document.querySelectorAll('.language-switch [data-lang]').forEach(b=>b.classList.toggle('active',b===btn));renderQueryLibrary();}));

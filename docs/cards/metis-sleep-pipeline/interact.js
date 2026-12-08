// amarbaro art interactivity (reusable on any art.amarbaro.com card page): sortable tables, status filter, search,
// click a .node to list every table row that names it. No dependencies; inlined by art-prod.
(function () {
  const css = `.ix-bar{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 0;margin-top:18px;background:var(--bg,#080B10)}
.ix-bar input{flex:1;min-width:180px;background:var(--surface,#0F141D);border:1px solid var(--border,#1E2736);color:var(--text-1,#F3F6FA);border-radius:6px;padding:8px 10px;font:14px var(--font-sans,Inter)}
.ix-bar button{background:var(--surface-2,#121926);border:1px solid var(--border,#1E2736);color:var(--text-2,#94A3B8);border-radius:6px;padding:7px 11px;font:12px var(--font-mono,monospace);cursor:pointer}
.ix-bar button.on{border-color:var(--accent,#9DAE51);color:var(--accent-light,#B5C862)}
th{cursor:pointer;user-select:none}th.asc::after{content:" ▲"}th.desc::after{content:" ▼"}
.node{cursor:pointer;transition:border-color .15s}.node:hover{border-color:var(--accent,#9DAE51)}.node.sel{border-color:var(--accent-light,#B5C862);box-shadow:0 0 0 2px var(--accent-soft,rgba(157,174,81,.12))}
tr.ix-hit td{background:rgba(157,174,81,.10)}
#ix-panel{position:fixed;right:16px;bottom:16px;width:min(460px,calc(100vw - 32px));max-height:55vh;overflow:auto;background:var(--surface,#0F141D);border:1px solid var(--accent,#9DAE51);border-radius:8px;padding:14px 16px;z-index:9;display:none;box-shadow:0 10px 40px rgba(0,0,0,.6)}
#ix-panel h3{font:700 13px var(--font-mono,monospace);color:var(--accent,#9DAE51);margin-bottom:8px;text-transform:uppercase}
#ix-panel li{font-size:13px}#ix-panel .x{float:right;cursor:pointer;color:var(--text-3,#77879E)}`
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st)
  // rows = table rows with cells, and timeline rows (.tl .row) of the NN network pages
  const rows = () => [...document.querySelectorAll('table tr, .tl .row')].filter(r => r.matches('.row') || r.querySelector('td'))
  const status = r => {
    const c = r.querySelector('.pass,.miss,.wait,.kill'); if (!c) return ''
    const s = c.className.match(/pass|miss|wait|kill/)[0]; return s === 'kill' ? 'miss' : s
  }
  // bar: search + status filter
  const bar = document.createElement('div'); bar.className = 'ix-bar'
  bar.innerHTML = '<input placeholder="search every table and timeline (arm, number, word)"><button data-s="">all</button><button data-s="pass">pass / keep</button><button data-s="miss">miss / kill</button><button data-s="wait">pending</button>'
  const head = document.querySelector('header'); head && head.after(bar)
  let want = '', q = ''
  const apply = () => rows().forEach(r => {
    const okS = !want || status(r) === want, okQ = !q || r.textContent.toLowerCase().includes(q)
    r.style.display = okS && okQ ? '' : 'none'
  })
  bar.querySelector('input').addEventListener('input', e => { q = e.target.value.trim().toLowerCase(); apply() })
  bar.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
    want = b.dataset.s; bar.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); apply()
  }))
  bar.querySelector('button').classList.add('on')
  // sortable tables: numbers numerically (first number in the cell), text otherwise
  const num = s => { const m = s.replace(/,/g, '').match(/-?\d+(\.\d+)?/); return m ? parseFloat(m[0]) : NaN }
  document.querySelectorAll('table').forEach(t => {
    const ths = [...t.querySelectorAll('th')]
    ths.forEach((th, i) => th.addEventListener('click', () => {
      const dir = th.classList.contains('asc') ? -1 : 1
      ths.forEach(x => x.classList.remove('asc', 'desc')); th.classList.add(dir > 0 ? 'asc' : 'desc')
      const body = [...t.querySelectorAll('tr')].filter(r => r.querySelector('td'))
      body.sort((a, b) => {
        const x = (a.children[i] || {}).textContent || '', y = (b.children[i] || {}).textContent || ''
        const nx = num(x), ny = num(y)
        return (isNaN(nx) || isNaN(ny) ? x.localeCompare(y) : nx - ny) * dir
      })
      body.forEach(r => r.parentNode.appendChild(r))
    }))
  })
  // node click: panel with every table row that shares the node's title words
  const panel = document.createElement('div'); panel.id = 'ix-panel'; document.body.appendChild(panel)
  document.querySelectorAll('.node').forEach(n => n.addEventListener('click', () => {
    document.querySelectorAll('.node').forEach(x => x.classList.toggle('sel', x === n))
    rows().forEach(r => r.classList.remove('ix-hit'))
    const title = (n.querySelector('h3') || n).textContent.trim()
    const words = title.toLowerCase().split(/[^a-z0-9]+/).filter(w => w.length >= 2)
    const hits = rows().filter(r => { const t = r.textContent.toLowerCase(); return words.some(w => t.includes(w)) })
    hits.forEach(r => r.classList.add('ix-hit'))
    const detail = [...n.querySelectorAll('p,.t')].map(e => e.textContent).join(' · ')
    panel.innerHTML = `<span class="x">close</span><h3>${title}</h3><p>${detail}</p><ul>${hits.slice(0, 14).map(r =>
      `<li>${[...r.children].map(c => c.textContent.replace(/[<>&]/g, '')).join(' | ')}</li>`).join('') || '<li>no table row names this stage</li>'}</ul>`
    panel.style.display = 'block'
    panel.querySelector('.x').addEventListener('click', () => { panel.style.display = 'none'; hits.forEach(r => r.classList.remove('ix-hit')) })
  }))
})()

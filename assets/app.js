    const categories = [...new Set(papers.map(p => p.category))];
    const storageKey = 'dc-driving-curriculum-v1';
    let completed = new Set(), category = 'All';
    const $ = id => document.getElementById(id);
    const escapeHtml = value => String(value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
    function storageError() { $('storage-note').textContent = '자동 저장을 사용할 수 없습니다. 현재 페이지에서만 진도가 유지됩니다.'; }
    try { const saved = JSON.parse(localStorage.getItem(storageKey) || '[]'); if (Array.isArray(saved)) completed = new Set(saved.filter(id => papers.some(p => p.id === id))); } catch { storageError(); }
    function setTheme(theme) { document.documentElement.dataset.theme = theme; $('theme-toggle').setAttribute('aria-label', theme === 'dark' ? '라이트 모드로 전환' : '다크 모드로 전환'); }
    try { const savedTheme = localStorage.getItem('dc-curriculum-theme'); setTheme(savedTheme === 'dark' || savedTheme === 'light' ? savedTheme : (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')); } catch { setTheme('light'); }
    $('theme-toggle').addEventListener('click', () => { const theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; setTheme(theme); try { localStorage.setItem('dc-curriculum-theme', theme); } catch {} });
    function renderFilters() {
      $('filters').innerHTML = ['All', ...categories].map(c => `<button class="filter" data-category="${escapeHtml(c)}" aria-pressed="${c === category}">${c === 'All' ? 'All papers' : escapeHtml(c)}<span>${c === 'All' ? papers.length : papers.filter(p => p.category === c).length}</span></button>`).join('');
    }
    function renderPapers() {
      const query = $('search-input').value.trim().toLowerCase();
      const status = $('status-filter').value;
      const visible = papers.filter(p => (category === 'All' || p.category === category) && (status === 'all' || (status === 'done' ? completed.has(p.id) : !completed.has(p.id))) && `${p.title} ${p.goal} ${p.tags.join(' ')} ${p.category} ${p.year} ${p.authors} ${p.venue}`.toLowerCase().includes(query));
      $('result-count').textContent = `${visible.length} ${visible.length === 1 ? 'paper' : 'papers'}${visible.length !== papers.length ? ' / 22' : ''}`;
      $('papers').innerHTML = visible.length ? visible.map(p => `<article class="paper ${completed.has(p.id) ? 'done' : ''}" id="paper-${p.id}"><input type="checkbox" data-id="${p.id}" ${completed.has(p.id) ? 'checked' : ''} aria-label="${escapeHtml(p.title)} 학습 완료"><div><div class="paper-title"><span class="paper-num">${String(p.id).padStart(2,'0')}</span><h3><a href="notes/${p.arxiv}.html">${escapeHtml(p.title)}</a></h3></div><div class="bibliography">${escapeHtml(p.authors)}<br><a href="${p.source}" target="_blank" rel="noopener noreferrer">${escapeHtml(p.venue)}</a></div><p class="goal">${escapeHtml(p.goal)}</p><div class="tags">${p.tags.map(t => `<span class="tag">${escapeHtml(t)}</span>`).join('')}</div></div><div class="paper-meta"><span class="category">${escapeHtml(p.category)}</span><span class="year">${p.year}</span><a class="paper-link" href="https://arxiv.org/abs/${p.arxiv}" target="_blank" rel="noopener noreferrer" aria-label="${escapeHtml(p.title)} arXiv 새 탭에서 열기">arXiv <svg class="icon"><use href="#external"/></svg></a></div></article>`).join('') : '<div class="empty"><strong>검색 결과가 없습니다.</strong>검색어나 분야, 학습 상태 필터를 변경해 보세요.</div>';
    }
    function renderProgress() {
      $('percent').textContent = `${Math.round(completed.size / papers.length * 100)}%`;
      $('completed-count').textContent = `${completed.size} of ${papers.length} completed`;
      $('total-progress').value = completed.size;
      $('progress-grid').innerHTML = papers.map(p => `<span class="cell ${completed.has(p.id) ? 'complete' : ''}" role="img" aria-label="${escapeHtml(p.title)}: ${completed.has(p.id) ? '완료' : '읽기 전'}" title="${p.id}. ${escapeHtml(p.title)} · ${completed.has(p.id) ? '완료' : '읽기 전'}"></span>`).join('');
    }
    $('filters').addEventListener('click', event => { const button = event.target.closest('button'); if (!button) return; category = button.dataset.category; for (const filter of $('filters').querySelectorAll('button')) filter.setAttribute('aria-pressed', filter === button); renderPapers(); });
    $('search-input').addEventListener('input', renderPapers);
    $('status-filter').addEventListener('change', renderPapers);
    $('papers').addEventListener('change', event => {
      if (!event.target.matches('input[data-id]')) return;
      const id = Number(event.target.dataset.id);
      event.target.checked ? completed.add(id) : completed.delete(id);
      try { localStorage.setItem(storageKey, JSON.stringify([...completed])); } catch { storageError(); }
      if ($('status-filter').value === 'all') event.target.closest('.paper').classList.toggle('done', event.target.checked);
      else { const next = event.target.closest('.paper').nextElementSibling || event.target.closest('.paper').previousElementSibling; const nextId = next?.id; renderPapers(); if (nextId) document.getElementById(nextId)?.querySelector('input').focus(); else $('status-filter').focus(); }
      renderProgress();
    });
    renderFilters(); renderPapers(); renderProgress();
  

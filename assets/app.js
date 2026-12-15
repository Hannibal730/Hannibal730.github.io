    const $ = id => document.getElementById(id);
    const escapeHtml = value => String(value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
    function setTheme(theme) { document.documentElement.dataset.theme = theme; $('theme-toggle').setAttribute('aria-label', theme === 'dark' ? '라이트 모드로 전환' : '다크 모드로 전환'); }
    try { const savedTheme = localStorage.getItem('dc-curriculum-theme'); setTheme(savedTheme === 'dark' || savedTheme === 'light' ? savedTheme : (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')); } catch { setTheme('light'); }
    $('theme-toggle').addEventListener('click', () => { const theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; setTheme(theme); try { localStorage.setItem('dc-curriculum-theme', theme); } catch {} });
    const thumbnails = new Map(
      [...document.querySelector('#note-images').content.querySelectorAll('[data-note]')]
        .map(entry => [entry.dataset.note, entry.dataset.src])
    );

    function paperThumbnail(paper) {
      const src = thumbnails.get(paper.slug);
      if (!src) return '';
      const url = new URL(src, new URL(`notes/${paper.slug}/`, document.baseURI));
      return `<a class="paper-thumbnail" href="notes/${paper.slug}/index.html" aria-label="${escapeHtml(paper.title)} 정리 보기"><img src="${escapeHtml(url.href)}" alt="" loading="lazy" width="112" height="72"></a>`;
    }

    function renderPapers() {
      const query = $('search-input').value.trim().toLowerCase();
      const visible = papers.filter(p => `${p.title} ${p.goal} ${p.tags.join(' ')} ${p.category} ${p.year} ${p.authors} ${p.venue}`.toLowerCase().includes(query));
      $('papers').innerHTML = visible.length ? visible.map(p => `<article class="paper" id="paper-${p.id}"><div><div class="paper-title"><span class="paper-num">${String(p.id).padStart(2,'0')}</span><h3><a href="notes/${p.slug}/index.html">${escapeHtml(p.title)}${p.hasNotes ? ' <span class="note-label"><svg class="icon" aria-hidden="true"><use href="#book"></use></svg> 정리 보기</span>' : ''}</a></h3></div><div class="bibliography">${escapeHtml(p.authors)}<br><span>${escapeHtml(p.venue)}</span></div><div class="tags">${p.tags.map(t => `<span class="tag">${escapeHtml(t)}</span>`).join('')}</div></div>${paperThumbnail(p)}<div class="paper-meta"><span class="category">${escapeHtml(p.category)}</span><a class="paper-link" href="https://arxiv.org/abs/${p.arxiv}" target="_blank" rel="noopener noreferrer" aria-label="${escapeHtml(p.title)} arXiv 새 탭에서 열기">arXiv <svg class="icon"><use href="#external"/></svg></a></div></article>`).join('') : '<div class="empty"><strong>검색 결과가 없습니다.</strong><button type="button" class="search-reset">검색 초기화</button></div>';
    }
    $('papers').addEventListener('click', event => {
      if (!event.target.closest('.search-reset')) return;
      const input = $('search-input');
      input.value = '';
      renderPapers();
      input.focus();
    });
    $('search-input').addEventListener('input', renderPapers);

    renderPapers();
  

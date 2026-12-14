const id = location.pathname.split('/').pop().replace('.html', '');
const paper = papers.find(p => p.arxiv === id);
const escapeText = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
try { document.documentElement.dataset.theme = localStorage.getItem('dc-curriculum-theme') || 'light'; } catch {}
if (paper) {
  document.title = paper.title + ' · Reading notes';
  document.getElementById('paper-info').innerHTML = `<h1>${escapeText(paper.title)}</h1><p class="bibliography">${escapeText(paper.authors)}<br>최초 공개: ${paper.year} · <span>${escapeText(paper.venue)}</span></p><p><a href="https://arxiv.org/abs/${paper.arxiv}" target="_blank" rel="noopener noreferrer">arXiv ↗</a></p><p>${escapeText(paper.goal)}</p>`;
}

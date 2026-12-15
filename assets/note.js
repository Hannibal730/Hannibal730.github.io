const slug = location.pathname.replace(/(?:index\.html)?$/, '').split('/').filter(Boolean).pop();
const paper = papers.find(p => p.slug === slug);
const escapeText = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
try { document.documentElement.dataset.theme = localStorage.getItem('dc-curriculum-theme') || 'light'; } catch {}
if (paper) {
  document.title = paper.title + ' · Reading notes';
  document.getElementById('paper-info').innerHTML = `<h1>${escapeText(paper.title)}</h1><div class="panel note-metadata"><p class="bibliography">${escapeText(paper.authors)}<br><span>${escapeText(paper.venue)}</span></p><p><a href="https://arxiv.org/abs/${paper.arxiv}" target="_blank" rel="noopener noreferrer">arXiv <svg class="icon external-link-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M14 3h7v7m0-7L10 14M10 3H4v17h17v-6"/></svg></a></p></div><p>${escapeText(paper.goal)}</p>`;
}

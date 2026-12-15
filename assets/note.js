const slug = location.pathname.replace(/(?:index\.html)?$/, '').split('/').filter(Boolean).pop();
const paper = papers.find(p => p.slug === slug);
const escapeText = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
try { document.documentElement.dataset.theme = localStorage.getItem('dc-curriculum-theme') || 'light'; } catch {}
if (paper) {
  document.title = paper.title + ' · Reading notes';
  document.getElementById('paper-info').innerHTML = `<h1>${escapeText(paper.title)}</h1><div class="tags">${paper.tags.map(tag => `<span class="tag">${escapeText(tag)}</span>`).join('')}<span class="category">${escapeText(paper.category)}</span></div><div class="panel note-metadata"><p class="bibliography">${escapeText(paper.authors)}<br><span>${escapeText(paper.venue)}</span></p><p><a href="https://arxiv.org/abs/${paper.arxiv}" target="_blank" rel="noopener noreferrer">arXiv <svg class="icon external-link-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M14 3h7v7m0-7L10 14M10 3H4v17h17v-6"/></svg></a></p></div>`;
}

const headings = document.querySelectorAll('.note-content h2, .note-content h4');
if (headings.length) {
  const toc = document.querySelector('.note-toc');
  const list = toc.querySelector('ul');
  const details = toc.querySelector('details');
  headings.forEach((heading, index) => {
    if (!heading.id) {
      let id = 'section-' + (index + 1);
      while (document.getElementById(id)) id += '-section';
      heading.id = id;
    }
    const item = document.createElement('li');
    if (heading.tagName === 'H4') item.className = 'subheading';
    const link = document.createElement('a');
    link.href = '#' + encodeURIComponent(heading.id);
    link.textContent = heading.textContent.trim();
    item.append(link);
    list.append(item);
  });
  const desktop = matchMedia('(min-width:900px)');
  const updateLayout = () => { details.open = desktop.matches; };
  updateLayout();
  desktop.addEventListener('change', updateLayout);
  toc.hidden = false;
}

const slug = location.pathname.replace(/(?:index\.html)?$/, '').split('/').filter(Boolean).pop();
const paper = papers.find(p => p.slug === slug);
const escapeText = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
try { document.documentElement.dataset.theme = localStorage.getItem('dc-curriculum-theme') || 'light'; } catch {}
if (paper) {
  document.title = paper.title + ' · Reading notes';
  document.getElementById('paper-info').innerHTML = `<h1>${escapeText(paper.title)}</h1><div class="tags">${paper.tags.map(tag => `<span class="tag">${escapeText(tag)}</span>`).join('')}<span class="category">${escapeText(paper.category)}</span></div><div class="panel note-metadata"><dl class="paper-citation">${paper.fullTitle ? `<dt>Title</dt><dd>${escapeText(paper.fullTitle)}</dd>` : ''}<dt>Authors</dt><dd>${escapeText(paper.authors)}</dd><dt>Venue</dt><dd>${escapeText(paper.venue)}</dd></dl><p><a href="https://arxiv.org/abs/${paper.arxiv}" target="_blank" rel="noopener noreferrer">arXiv <svg class="icon external-link-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M14 3h7v7m0-7L10 14M10 3H4v17h17v-6"/></svg></a></p></div>`;
}

const article = document.querySelector('.note-content');
const subsectionHeading = 'h2';
const headingSelector = 'h1, h2';
const headings = article.querySelectorAll(headingSelector);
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
    if (heading.matches(subsectionHeading)) item.className = 'subheading';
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
  const links = list.querySelectorAll('a');
  const trail = article.querySelector('.reading-trail');
  const parentTitle = trail.querySelector('strong');
  const childTitle = trail.querySelector('span');
  const markers = [...article.querySelectorAll(headingSelector + ', .subsection-label')].map(element => ({
    element,
    title: element.textContent.trim()
  }));

  function updateTrail() {
    const edge = 0;
    let parent = '';
    let child = '';
    if (article.getBoundingClientRect().bottom > edge) {
      for (const {element, title} of markers) {
        const bounds = element.getBoundingClientRect();
        if (bounds.top > edge) break;
        if (element.matches(headingSelector)) {
          parent = element.matches(subsectionHeading) && bounds.bottom <= edge ? title : '';
          child = '';
        } else {
          child = bounds.bottom <= edge ? title : '';
        }
      }
    }
    if (parentTitle.textContent !== parent) parentTitle.textContent = parent;
    if (childTitle.textContent !== child) childTitle.textContent = child;
    trail.hidden = !parent;
  }
  let active;
  function markSection() {
    updateTrail();
    let index = 0;
    while (index + 1 < headings.length && headings[index + 1].getBoundingClientRect().top <= 32) index++;
    if (window.scrollY > 0 && window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) index = headings.length - 1;
    if (links[index] === active) return;
    active?.removeAttribute('aria-current');
    active = links[index];
    active.setAttribute('aria-current', 'location');
  }
  markSection();
  window.addEventListener('scroll', markSection, { passive:true });
  window.addEventListener('resize', markSection);
  new ResizeObserver(markSection).observe(article);
}

for (const img of document.querySelectorAll('.note-content img')) {
  if (img.closest('a')) continue;
  const link = document.createElement('a');
  link.className = 'image-original';
  link.href = img.currentSrc || img.src;
  link.target = '_blank';
  link.rel = 'noopener';
  link.setAttribute('aria-label', (img.alt || '그림') + ' 원본 새 탭에서 열기');
  img.replaceWith(link);
  link.append(img);
}

if (paper) {
  const index = papers.indexOf(paper);
  const nav = document.querySelector('.paper-navigation');
  for (const [direction, neighbor] of [['prev', papers[index - 1]], ['next', papers[index + 1]]]) {
    if (!neighbor) continue;
    const link = document.createElement('a');
    link.rel = direction;
    link.href = '../' + neighbor.slug + '/index.html';
    link.className = 'note-nav-link';
    const arrow = document.createElement('span');
    arrow.className = 'note-nav-arrow';
    arrow.setAttribute('aria-hidden', 'true');
    const title = document.createElement('span');
    title.textContent = neighbor.title;
    link.append(title);
    if (direction === 'prev') link.prepend(arrow);
    else link.append(arrow);
    nav.append(link);
  }
}

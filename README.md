# E2E Driving Curriculum

GitHub Pages uses Jekyll to build the Markdown notes. A local preview of the full site requires a Jekyll build.

- `index.html`: 논문 목록 화면
- `assets/style.css`: 공통 디자인
- `assets/papers.js`: 커리큘럼 및 저자·게재지 정보
- `assets/app.js`: 검색, 필터, 학습 진도
- `assets/note.js`: 논문 정리 페이지의 공통 헤더
- notes/<paper-slug>/index.md: editable note content

Edit index.md in the paper folder. Keep layout: paper-note in the front matter and add math: true for notes with formulas. Kramdown uses double-dollar delimiters for inline and display math.

목록의 연도는 제공된 커리큘럼의 최초 공개 연도이며, 학회·저널 게재 연도와 다를 수 있습니다. 게재지 링크는 확인 출처입니다. arXiv만 확인된 항목은 게재지 미확인으로 표시합니다. 저자 및 게재지 확인일: 2026-12-15.

Place images next to index.md and link to them with a relative path such as ./architecture.png.

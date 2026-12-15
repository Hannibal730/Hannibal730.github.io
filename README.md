# E2E Driving Curriculum

index.html을 브라우저로 열거나 전체 폴더를 GitHub Pages에 배포하세요. 빌드 과정 없이 작동합니다.

- `index.html`: 논문 목록 화면
- `assets/style.css`: 공통 디자인
- `assets/papers.js`: 커리큘럼 및 저자·게재지 정보
- `assets/app.js`: 검색, 필터, 학습 진도
- `assets/note.js`: 논문 정리 페이지의 공통 헤더
- `notes/<paper-slug>/index.html`: 각 논문의 정리 내용

논문 정리는 해당 notes HTML의 article 안에 작성합니다. 예: DAgger는 `notes/dagger/index.html`. 공통 스타일이나 저자 정보는 정리 파일마다 수정할 필요가 없습니다. 정리 페이지에는 빈 템플릿만 준비되어 있습니다.

목록의 연도는 제공된 커리큘럼의 최초 공개 연도이며, 학회·저널 게재 연도와 다를 수 있습니다. 게재지 링크는 확인 출처입니다. arXiv만 확인된 항목은 게재지 미확인으로 표시합니다. 저자 및 게재지 확인일: 2026-12-15.

Place paper figures alongside its index.html and reference them with a relative path such as `./architecture.png`.

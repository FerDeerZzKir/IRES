# Перевірка перед push

Обов'язково, одна команда:

    git add -A && git status --short | grep -E "data/(raw|processed|interim|external)/|checkpoints/|^.. (data\.js|standalone\.html)$|\.(pth|pt|ckpt|safetensors|pkl|joblib|csv\.gz)$"

Якщо вона щось вивела — СТОП, ці файли не можна публікувати:

* `data/raw/` — MPRA-дані Yuria-Pharm. README організатора: надані для навчальних
  цілей, перед поширенням потрібен їхній дозвіл.
* `.pth` / `.pt` — ваги по 380–1200 МБ, GitHub не прийме файли понад 100 МБ.

Якщо вивід порожній — можна комітити.

Додатково перевірити розмір того, що піде:

    git count-objects -vH

Репозиторій має важити одиниці мегабайтів. Якщо сотні — щось велике просочилося.

## Що має бути в репозиторії

Код (`src/`, `scripts/`), `README.md`, `environment.yml`, `requirements.txt`,
`CLAUDE.md`, `Makefile`, `demo/index.html`, порожні теки з `.gitkeep`.

Користувач кладе дані організатора у `data/raw/` сам — README це описує.
Саме це і є «відтворюваний репозиторій» за умовою: код відтворює результат,
дані лишаються у правовласника.

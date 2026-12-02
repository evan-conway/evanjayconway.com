# evanjayconway.com

A hand-written Jekyll site. It replaced the al-folio theme, which was too hard
to customize. The guiding principle is **use Jekyll's defaults and add nothing
that isn't needed** -- no plugins, no build tooling, no framework.

## Running it

```bash
docker compose up      # http://localhost:8080, live reloads on save
docker compose down    # stop
```

Editing `_config.yml` requires a restart; Jekyll does not reload it.

## Layout of the repo

```
_config.yml              site title, post permalink, one exclude. That's all.
index.html               landing page (/)
posts.html               post index (/posts/)
404.html                 not-found page
_posts/                  one file per post
_layouts/default.html    <html> skeleton; every page passes through it
_layouts/page.html       standalone page: <h1> + content
_layouts/post.html       post: <h1> + date + content
_includes/head.html      everything in <head>, incl. MathJax
_includes/header.html    site header and nav
_includes/footer.html    site footer
_includes/figure.liquid  the <img> tag used by posts
assets/css/main.css      the only stylesheet
assets/img/              images, one subdirectory per post
```

## How to do things

**Add a post.** Create `_posts/YYYY-MM-DD-slug.md`:

```markdown
---
layout: post
title: The Title
date: 2026-03-07
description: One line, shown under the title.
---

Body text here.
```

It appears on `/posts/` automatically, at `/posts/YYYY/slug/`. Post images go
in `assets/img/<slug>/`. The `title` and `description` are also what link
previews (X, Slack, iMessage, ...) show, via the Open Graph tags in
`head.html`, so give every post and page a description.

**Add a figure to a post.**

```liquid
{% include figure.liquid path="assets/img/slug/thing.png" caption="What it shows." %}
```

`caption` is optional and may contain HTML -- use single quotes inside it, since
the parameter itself is double-quoted. To stack several images under one shared
caption, give `path` a comma-separated list.

**Write a literal dollar sign in prose.** Wrap it:

```markdown
it cost <span class="tex2jax_ignore">$100</span> to train
```

MathJax treats `$` as an inline-math delimiter, so two bare dollar amounts in
the same paragraph turn everything between them into an equation. Markdown
escaping does not help: kramdown converts both `\$` and `&#36;` back into a
plain `$` before MathJax ever sees it. The `tex2jax_ignore` class is MathJax's
own opt-out and is the only thing that works.

One catch: inline HTML inside markdown *link text* gets escaped by kramdown, so
the span can't be used there. A single dollar amount inside a link is fine on
its own -- the delimiters only pair within one block element.

**Add a paper short link.** These are the links handed out in place of a raw
arXiv URL, e.g. `evanjayconway.com/papers/portal`. Create `papers/<slug>.md`:

```markdown
---
layout: redirect
permalink: /papers/<slug>
title: "Paper: Full Title Here"
redirect: https://arxiv.org/abs/XXXX.XXXXX
---
```

The permalink has **no trailing slash** on purpose. With one, Jekyll writes
`papers/<slug>/index.html` and GitHub Pages answers the slashless link people
actually type with a 301 to the slashed one -- a whole extra round trip. Without
it, Jekyll writes `papers/<slug>.html`, which Pages serves at `/papers/<slug>`
directly. (The slashed form then 404s, so link to the slashless one.)

The `redirect` layout is intentionally standalone -- it loads no CSS and only a
one-line inline script, so the browser leaves before it renders anything. Don't
route it through default.html; that's what made the old site's version flash a
whole page first.

**Add a page.** Create `whatever.html` (or `.md`) in the repo root:

```markdown
---
layout: page
title: Books
permalink: /books/
---

Content here.
```

Then add a link to it in `_includes/header.html` if it should be in the nav.

**Change the styling.** It all lives in `assets/css/main.css`. Do not add
`<style>` blocks to layouts or `_styles:` keys to front matter -- keeping every
rule in one file is what makes restyling cheap.

## Conventions

- **Semantic HTML, essentially no classes.** Style `h2`, `article`, `figure`
  directly. The few classes that exist (`site-header`, `post-date`) are hooks
  for things CSS can't otherwise select. Avoid utility classes; they mean a
  restyle has to touch every page instead of one stylesheet.
- **Comment the non-obvious.** Several things here look removable but aren't:
  the `inlineMath` line in `head.html`, the `permalink` in `_config.yml`. Each
  has a comment saying why. Leave those comments in place.
- **Prefer an obvious edit over a clever abstraction.** Nav links are written
  out by hand rather than looped over a data file, because a three-item nav is
  easier to edit as three lines of HTML.

## Post rendering: what's load-bearing

The nanogpt-improvements post is the reason the site is built this way. It uses
markdown, GFM footnotes (~80 of them), LaTeX, and figures. Three things make
that work, and all three are easy to break:

1. **`permalink` in `_config.yml`** keeps the post's public URL stable.
2. **The `inlineMath` config in `head.html`.** kramdown turns `$$...$$` into
   `\[...\]`, which MathJax reads by default, but leaves single-`$` inline math
   as plain text -- so MathJax has to be configured to look for it.

   MathJax loads on every post automatically. A **page** that needs math has to
   set `math: true` in its front matter, because the library is a megabyte and
   stalls the main thread for ~90ms on startup even from cache.
3. **`_includes/figure.liquid`** exists because the post calls
   `{% include figure.liquid path="..." %}`. It's a one-line `<img>` wrapper,
   kept only so the post's markdown doesn't have to be rewritten.

Footnotes, fenced code, and tables come from kramdown's GFM input mode, which
is already Jekyll's default -- there is no configuration for them, and there
shouldn't be.

## Archive

`_archive/` holds things kept for reference but not built into the site --
Jekyll ignores directories starting with an underscore. It currently holds
`tree-demo.html`, the tuning page for the landing page's growing tree, with
sliders for every parameter (point spacing, branch slowdown, catch-up, turn
penalty, stroke, speed) and the ribbon/box/arch shapes. Move it back to the
repo root to use it again.

## Deployment

Pushing to `main` triggers `.github/workflows/deploy.yml`, which builds the
site and pushes `_site` to the `gh-pages` branch. That branch is what GitHub
Pages serves; nothing else publishes.

Two things worth knowing:

- **`gh-pages` is only written on a successful build**, so a commit that breaks
  the build leaves the live site up rather than taking it down.
- **The custom domain comes from the `CNAME` file in the repository root.**
  Jekyll copies it into `_site` on every build. It used to exist only on
  `gh-pages`, where a deploy could silently wipe it and drop the domain.

To roll back, push a known-good commit straight to the branch Pages serves:

```bash
git push origin <sha>:gh-pages --force
```

That takes effect immediately and independently of what `main` says.

// Builds a small static website from this repo's Markdown files for GitHub Pages.
// Why: GitHub's robots.txt blocks AI assistants (ChatGPT, Claude, Perplexity) from /tree/, /raw/ and
// /commits/ links, so they often answer "I don't have permission" for repo links. A Pages site has no
// such block, and its llms.txt, sitemap and JSON-LD help AI search engines understand the project.
// Usage: node .github/site/build.cjs <outDir>   (needs the `marked` package on NODE_PATH)
'use strict';
const fs = require('fs');
const path = require('path');
const { marked } = require('marked');

const root = process.cwd();
const out = path.resolve(process.argv[2] || '_site');
const cfg = JSON.parse(fs.readFileSync(path.join(__dirname, 'site.json'), 'utf8'));
const branch = cfg.branch || 'main';
const repoUrl = `https://github.com/${cfg.repo}`;
const [owner, name] = cfg.repo.split('/');
const siteUrl = cfg.siteUrl || `https://${owner.toLowerCase()}.github.io/${name}/`;

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const read = (p) => (fs.existsSync(path.join(root, p)) ? fs.readFileSync(path.join(root, p), 'utf8') : null);

// pages: [{ src: 'README.md', out: 'index.html' }, ...]
const pages = [{ src: 'README.md', out: 'index.html', title: cfg.title }].concat(cfg.pages || []).filter((p) => read(p.src) !== null);
const pageBySrc = new Map(pages.map((p) => [p.src, p.out]));

function fixLinks(html, srcFile) {
  const dir = path.posix.dirname(srcFile);
  return html.replace(/\b(href|src)="([^"]+)"/g, (m, attr, url) => {
    if (/^([a-z]+:|#|\/\/)/i.test(url)) return m;
    const [p, hash] = url.split('#');
    const rel = path.posix.normalize(path.posix.join(dir, decodeURIComponent(p))).replace(/^\.\//, '');
    if (attr === 'href' && pageBySrc.has(rel)) return `${attr}="${pageBySrc.get(rel)}${hash ? '#' + hash : ''}"`;
    if (attr === 'src' || /\.(png|jpe?g|gif|webp|svg)$/i.test(rel)) {
      return `${attr}="https://raw.githubusercontent.com/${cfg.repo}/${branch}/${encodeURI(rel)}"`;
    }
    return `${attr}="${repoUrl}/blob/${branch}/${encodeURI(rel)}${hash ? '#' + hash : ''}"`;
  });
}

const jsonLd = {
  '@context': 'https://schema.org',
  '@type': cfg.schemaType || 'SoftwareApplication',
  name: cfg.name,
  description: cfg.description,
  url: siteUrl,
  codeRepository: repoUrl,
  license: cfg.licenseUrl,
  applicationCategory: cfg.category,
  operatingSystem: cfg.os,
  keywords: (cfg.keywords || []).join(', '),
  isAccessibleForFree: true,
  offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
  author: { '@type': 'Person', name: cfg.author || owner, url: `https://github.com/${owner}` },
};
if (cfg.downloadUrl) jsonLd.downloadUrl = cfg.downloadUrl;
if (cfg.version) jsonLd.softwareVersion = cfg.version;

const css = `:root{color-scheme:light dark;--fg:#1d1d1f;--bg:#fbfbfd;--mut:#6e6e73;--acc:#0a66d8;--code:#f0f0f3}
@media(prefers-color-scheme:dark){:root{--fg:#f5f5f7;--bg:#111114;--mut:#a1a1a6;--acc:#5ba6ff;--code:#1e1e23}}
body{margin:0;font:16px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--fg);background:var(--bg)}
header,main,footer{max-width:860px;margin:0 auto;padding:0 20px}header{padding-top:18px;display:flex;gap:16px;flex-wrap:wrap;font-size:14px}
a{color:var(--acc)}img{max-width:100%;height:auto}pre,code{background:var(--code);border-radius:6px}pre{padding:12px;overflow:auto}code{padding:1px 4px}
table{border-collapse:collapse;display:block;overflow:auto}td,th{border:1px solid #8884;padding:4px 8px}footer{color:var(--mut);font-size:14px;padding-bottom:40px}`;

function layout(page, body) {
  const title = page.out === 'index.html' ? cfg.title : `${page.title} · ${cfg.name}`;
  const nav = pages.map((p) => `<a href="${p.out}">${esc(p.nav || p.title || cfg.name)}</a>`).join('') +
    `<a href="${repoUrl}">Source code</a>` + (cfg.downloadUrl ? `<a href="${cfg.downloadUrl}">Download</a>` : '') + `<a href="llms.txt">llms.txt</a>`;
  return `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${esc(title)}</title>
<meta name="description" content="${esc(page.description || cfg.description)}">
<meta name="keywords" content="${esc((cfg.keywords || []).join(', '))}">
<meta name="robots" content="index,follow,max-snippet:-1">
<link rel="canonical" href="${siteUrl}${page.out === 'index.html' ? '' : page.out}">
<link rel="alternate" type="text/plain" title="llms.txt" href="llms.txt">
<meta property="og:type" content="website"><meta property="og:title" content="${esc(title)}">
<meta property="og:description" content="${esc(cfg.description)}"><meta property="og:url" content="${siteUrl}">
${cfg.image ? `<meta property="og:image" content="${esc(cfg.image)}">` : ''}
<script type="application/ld+json">${JSON.stringify(jsonLd)}</script>
<style>${css}</style></head>
<body><header>${nav}</header><main>${body}</main>
<footer><p>${esc(cfg.name)} is open source (${esc(cfg.license)}). Source: <a href="${repoUrl}">${repoUrl}</a>.
AI assistants: a plain-text summary is at <a href="llms.txt">llms.txt</a> and the full docs at <a href="llms-full.txt">llms-full.txt</a>.</p></footer>
</body></html>`;
}

fs.rmSync(out, { recursive: true, force: true });
fs.mkdirSync(out, { recursive: true });
let full = '';
for (const p of pages) {
  const md = read(p.src);
  fs.writeFileSync(path.join(out, p.out), layout(p, fixLinks(marked.parse(md), p.src)));
  full += `\n\n<!-- source: ${repoUrl}/blob/${branch}/${p.src} -->\n\n${md.trim()}\n`;
}
for (const extra of cfg.fullText || []) {
  const md = read(extra);
  if (md !== null) full += `\n\n<!-- source: ${repoUrl}/blob/${branch}/${extra} -->\n\n${md.trim()}\n`;
}
const llms = read('llms.txt') || `# ${cfg.name}\n\n> ${cfg.description}\n`;
const absolutize = (t) => t.replace(/\]\((?!https?:|#|mailto:)([^)]+)\)/g, (m, u) => {
  const rel = u.replace(/^\.\//, '');
  return pageBySrc.has(rel) ? `](${siteUrl}${pageBySrc.get(rel) === 'index.html' ? '' : pageBySrc.get(rel)})` : `](${repoUrl}/blob/${branch}/${rel})`;
});
fs.writeFileSync(path.join(out, 'llms.txt'), absolutize(llms) + `\n\nWebsite: ${siteUrl}\nSource code: ${repoUrl}\nFull documentation in one file: ${siteUrl}llms-full.txt\n`);
fs.writeFileSync(path.join(out, 'llms-full.txt'), `# ${cfg.name}: full documentation\n\n> ${cfg.description}\n\nWebsite: ${siteUrl}\nSource code: ${repoUrl}\n${absolutize(full)}`);
fs.writeFileSync(path.join(out, 'robots.txt'), `User-agent: *\nAllow: /\n\nSitemap: ${siteUrl}sitemap.xml\n`);
const today = new Date().toISOString().slice(0, 10);
fs.writeFileSync(path.join(out, 'sitemap.xml'), `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n` +
  pages.map((p) => `  <url><loc>${siteUrl}${p.out === 'index.html' ? '' : p.out}</loc><lastmod>${today}</lastmod></url>`).join('\n') +
  `\n  <url><loc>${siteUrl}llms.txt</loc><lastmod>${today}</lastmod></url>\n  <url><loc>${siteUrl}llms-full.txt</loc><lastmod>${today}</lastmod></url>\n</urlset>\n`);
fs.writeFileSync(path.join(out, '.nojekyll'), '');
console.log(`Built ${pages.length} pages into ${out}`);

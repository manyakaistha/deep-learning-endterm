/* Markdown + LaTeX renderer shared by the Node build and the browser. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory;
  else root.DLRender = factory(root.katex, root.markdownit);
})(typeof self !== 'undefined' ? self : this, function (katex, markdownit) {
  const md = markdownit({ html: false, linkify: false, breaks: false });
  const mdTrusted = markdownit({ html: true, linkify: false, breaks: false });
  const open = '\uE000', close = '\uE001';
  function hold(src) {
    const kept = [];
    const text = String(src ?? '').replace(/\\\$/g, '\uE002')
      .replace(/\$\$([\s\S]+?)\$\$|\$([^$]+?)\$/g, (_, d, i) => { kept.push([d ?? i, d !== undefined]); return open + (kept.length - 1) + close; });
    return [text, kept];
  }
  function fill(html, kept) {
    return html.replace(/\uE000(\d+)\uE001([).,;:!?]+)/g, (m, k) => !kept[+k][1] && kept[+k][0].length < 26 ? `<span class="nw">${m}</span>` : m).replace(/\uE000(\d+)\uE001/g, (_, k) => (h => !kept[+k][1] && kept[+k][0].length > 40 ? `<span class="mwide">${h}</span>` : h)(katex.renderToString(kept[+k][0].replace(/\uE002/g, '\\$'), { displayMode: kept[+k][1], throwOnError: false, strict: false })))
      .replace(/\uE002/g, '$').replace(/<table>/g, '<div class="table"><table>').replace(/<\/table>/g, '</table></div>');
  }
  return {
    block(src, trusted) { const [t, k] = hold(src); return fill((trusted ? mdTrusted : md).render(t), k); },
    inline(src) { const [t, k] = hold(src); return fill(md.renderInline(t), k); }
  };
});

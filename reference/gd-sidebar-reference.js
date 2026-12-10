/**
 * Shared sidebar for Great Docs
 *
 * A long reference sidebar is written once to a copy of this script instead
 * of into every page that shows it (see `share-sidebars.py`). Each of those
 * pages keeps Quarto's short sidebar and loads the script from inside it:
 *
 *   <script src="gd-sidebar-reference.js" data-page="reference/a.html"></script>
 *
 * The script runs while the page loads, before the scripts that read the
 * sidebar, and replaces the short sidebar with the full one as Quarto renders
 * it on the page: links rebased to the page, the page's own link marked as
 * current and the sections around it open.
 *
 * Quarto 1 writes sidebar links from the site root (`../reference/a.html`);
 * Quarto 2 (experimental) writes them from the page (`a.html`) and marks up
 * collapsed sections a little differently. The script reads both.
 *
 * `share-sidebars.py` replaces the `GD_SHARED_SIDEBAR` placeholder with
 * `{"template": <the page the sidebar was rendered on>, "nav": <its HTML>}`.
 */
(function (sidebar) {
  "use strict";

  var UL_TAG = /<(\/?)ul(?:\s[^>]*)?>/g;
  var UL_COLLAPSED =
    '<ul id="([^"]+)"(?: aria-labelledby="[^"]*")?' +
    ' class="collapse list-unstyled sidebar-section depth\\d+ ?">';
  var LINK = /(\s(?:href|src)=")([^"]*)/g;
  var NOT_RELATIVE = /^(?:[a-zA-Z][a-zA-Z0-9+.-]*:|[\/#?])/;

  function escapeRegExp(text) {
    return text.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&");
  }

  /** The prefix Quarto gives links on a page to reach the site root */
  function offset(page) {
    var depth = page.split("/").length - 1;
    return depth ? new Array(depth + 1).join("../") : "./";
  }

  function dirname(page) {
    var slash = page.lastIndexOf("/");
    return slash === -1 ? "" : page.slice(0, slash);
  }

  /** The segments of a relative path with `.` and `..` resolved */
  function segments(path) {
    var parts = [];
    path.split("/").forEach(function (part) {
      if (part === "" || part === ".") return;
      if (part === ".." && parts.length && parts[parts.length - 1] !== "..") {
        parts.pop();
      } else {
        parts.push(part);
      }
    });
    return parts;
  }

  /** The relative path from directory `start` to `path`, as `posixpath.relpath` gives it */
  function relpath(path, start) {
    var to = segments(path);
    var from = segments(start);
    var common = 0;
    while (common < to.length && common < from.length && to[common] === from[common]) {
      common++;
    }
    var parts = [];
    for (var i = common; i < from.length; i++) parts.push("..");
    return parts.concat(to.slice(common)).join("/") || ".";
  }

  /** Point the links of a sidebar taken from page `source` at page `target` */
  function rebase(nav, source, target) {
    var from = offset(source);
    var to = offset(target);
    var sourceDir = dirname(source);
    var targetDir = dirname(target);
    return nav.replace(LINK, function (match, attribute, url) {
      if (url.indexOf(from) === 0) return attribute + to + url.slice(from.length);
      if (sourceDir === targetDir || !url || NOT_RELATIVE.test(url)) return match;
      // A link from the page, as Quarto 2 writes it
      var parts = /^([^#?]*)(.*)$/.exec(url);
      var path = parts[1];
      var moved = relpath(sourceDir ? sourceDir + "/" + path : path, targetDir);
      return attribute + moved + (/\/$/.test(path) ? "/" : "") + parts[2];
    });
  }

  /** Open a collapsed sidebar section, as Quarto does around the current page */
  function expand(nav, sectionId) {
    var id = escapeRegExp(sectionId);
    nav = nav.replace(
      new RegExp(
        '(<ul id="' +
          id +
          '"(?: aria-labelledby="[^"]*")? class="collapse list-unstyled sidebar-section' +
          ' depth\\d+) ?">'
      ),
      '$1 show">'
    );
    return nav.replace(
      new RegExp(
        '(class="[^"]*?) collapsed(" data-bs-toggle="collapse" data-bs-target="#' +
          id +
          '"\\s+(?:role="navigation"|aria-controls="' +
          id +
          '") aria-expanded=)"false"',
        "g"
      ),
      '$1$2"true"'
    );
  }

  /** The template's sidebar as Quarto renders it on `page` */
  function forPage(nav, template, page) {
    nav = rebase(nav, template, page);
    var prefix = offset(page);
    var targets = [prefix + page, page.slice(page.lastIndexOf("/") + 1)];
    if (/\/index\.html$/.test(page)) {
      targets.push(prefix + page.slice(0, -"index.html".length));
    }
    var link = new RegExp(
      '<a href="(?:' +
        targets.map(escapeRegExp).join("|") +
        ')" class="sidebar-item-text sidebar-link(?=")'
    ).exec(nav);
    if (link === null) return nav;
    var linkEnd = link.index + link[0].length;

    // The sections that hold the link, and the link's own section if it has one
    var openSections = [];
    var before = nav.slice(0, link.index);
    var tag;
    while ((tag = UL_TAG.exec(before)) !== null) {
      if (tag[1]) {
        openSections.pop();
      } else {
        openSections.push(tag[0]);
      }
    }
    var nextItem = nav.indexOf("<li", linkEnd);
    var own = new RegExp(UL_COLLAPSED).exec(
      nav.slice(linkEnd, nextItem === -1 ? nav.length : nextItem)
    );

    nav = nav.slice(0, linkEnd) + " active" + nav.slice(linkEnd);
    var collapsed = [];
    openSections.forEach(function (section) {
      var match = new RegExp("^" + UL_COLLAPSED).exec(section);
      if (match) collapsed.push(match[1]);
    });
    if (own) collapsed.push(own[1]);
    collapsed.forEach(function (sectionId) {
      nav = expand(nav, sectionId);
    });
    return nav;
  }

  var script = document.currentScript;
  var element = script && script.parentNode;
  if (!element || element.id !== "quarto-sidebar") return;
  element.innerHTML = forPage(sidebar.nav, sidebar.template, script.getAttribute("data-page"));
})({"template": "reference/gd-sidebar-reference.html", "nav": "\n    <div class=\"sidebar-menu-container\"> \n    <ul class=\"list-unstyled mt-1\">\n        <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/index.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">API Index</span></a>\n  </div>\n</li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-1\" aria-controls=\"quarto-sidebar-section-1\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-1-label\">Channels</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-1\" aria-labelledby=\"quarto-sidebar-section-1-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/Channel.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">Channel</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-2\" aria-controls=\"quarto-sidebar-section-2\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-2-label\">Task pools</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-2\" aria-labelledby=\"quarto-sidebar-section-2-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/Pool.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">Pool</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/Task.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">Task</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/Map.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">Map</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/PreparedMap.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">PreparedMap</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/PoolExecutor.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">PoolExecutor</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-3\" aria-controls=\"quarto-sidebar-section-3\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-3-label\">Cross-language interop</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-3\" aria-labelledby=\"quarto-sidebar-section-3-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/call.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">call</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/launcher.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">launcher</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/r_launcher.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">r_launcher</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/Frame.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">Frame</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/DimArray.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">DimArray</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-4\" aria-controls=\"quarto-sidebar-section-4\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-4-label\">Outcomes and errors</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-4\" aria-labelledby=\"quarto-sidebar-section-4-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/Sentinel.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">Sentinel</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/is_sentinel.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">is_sentinel</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/is_remote_error.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">is_remote_error</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/MizuError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">MizuError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/ShmError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">ShmError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/StartupError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">StartupError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/SubmitTimeoutError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">SubmitTimeoutError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/SlotsExhaustedError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">SlotsExhaustedError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/StoppedError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">StoppedError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/CancelledError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">CancelledError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/TaskError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">TaskError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/WorkerDiedError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">WorkerDiedError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/TaskLostError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">TaskLostError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/DeclinedError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">DeclinedError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/ForeignPayloadError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">ForeignPayloadError</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/ConcurrentUseError.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">ConcurrentUseError</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-5\" aria-controls=\"quarto-sidebar-section-5\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-5-label\">Housekeeping</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-5\" aria-labelledby=\"quarto-sidebar-section-5-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/default_pool.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">default_pool</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/set_default_pool.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">set_default_pool</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/using_pool.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">using_pool</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/current_pool.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">current_pool</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/current_rng.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">current_rng</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../reference/prune.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">prune</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n    </ul>\n    </div>\n"});

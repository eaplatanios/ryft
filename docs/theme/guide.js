// Enhancements for the Ryft guide. The chapters, examples and backend alternatives remain readable without this script.
(function () {
    "use strict";

    // ---------------------------------------------------------------------------------------------------------------
    // Tabs
    //
    // A chapter wraps alternative sections in `<div class="tabs" data-tabs-key="backend">`. Each direct child heading
    // starts one alternative. Without this script, and in print, the sections follow each other under their headings.
    // With it they become a tab list that follows the WAI-ARIA tabs pattern. Groups with the same key change together
    // and remember the choice, and a link to a heading or to anything inside a panel opens that panel.
    // ---------------------------------------------------------------------------------------------------------------

    const STORAGE_PREFIX = "ryft-guide-tabs:";
    const groups = [];

    // What a reader should know before choosing a tab, by the key of the group and the label of the tab. The note
    // appears under the tab on hover and on keyboard focus, and the tab names it as its description.
    const TAB_NOTES = {
        backend: {
            Reference:
                "Ryft's reference arrays. Every operation runs on the host CPU as soon as the program reaches it, " +
                "using plain code that is easy to check and not tuned for speed. It needs no native library and " +
                "has no accelerator support. Use it for tests, small examples and checking results.",
            XLA:
                "Use XLA to compile array programs for a CPU or an accelerator. The first build downloads a native " +
                "library of about 160 MB unless it is cached. You can run these examples on a CPU. An accelerator " +
                "also needs a compatible plugin and runtime.",
        },
    };
    const NOTE_DELAY = 350;

    function stored(key) {
        try {
            return localStorage.getItem(STORAGE_PREFIX + key);
        } catch (error) {
            return null;
        }
    }

    function store(key, label) {
        try {
            localStorage.setItem(STORAGE_PREFIX + key, label);
        } catch (error) {
            // The choice still applies to this page.
        }
    }

    function show(group, label) {
        const chosen = group.entries.find((entry) => entry.label === label);
        if (!chosen) {
            return false;
        }
        for (const entry of group.entries) {
            const selected = entry === chosen;
            entry.tab.setAttribute("aria-selected", String(selected));
            entry.tab.tabIndex = selected ? 0 : -1;
            entry.panel.hidden = !selected;
        }
        return true;
    }

    // Shows `label` in every group that shares the key of `group`. The tab list that was used keeps its place on the
    // screen, even when panels above it change height.
    function select(group, label, remember) {
        const top = group.list.getBoundingClientRect().top;
        for (const other of groups) {
            if (other === group || (group.key && other.key === group.key)) {
                show(other, label);
            }
        }
        if (remember && group.key) {
            store(group.key, label);
        }
        // Keep an explicit backend link in sync with the visible panel. Otherwise choosing Reference at #xla
        // leaves #xla in the address bar and following the same link again fires no hashchange event.
        if (remember && group.entries.some(({ heading }) => window.location.hash === "#" + heading.id)) {
            const chosen = group.entries.find((entry) => entry.label === label);
            history.replaceState(history.state, "", "#" + chosen.heading.id);
        }
        window.scrollBy(0, group.list.getBoundingClientRect().top - top);
    }

    function onKeydown(group, event) {
        const tabs = group.entries.map((entry) => entry.tab);
        const current = tabs.indexOf(event.currentTarget);
        const moves = {
            ArrowRight: (current + 1) % tabs.length,
            ArrowLeft: (current - 1 + tabs.length) % tabs.length,
            Home: 0,
            End: tabs.length - 1,
        };
        if (!(event.key in moves) || event.altKey || event.ctrlKey || event.metaKey) {
            return;
        }
        // mdBook turns the page on the arrow keys from a listener on the document, so the event stops here.
        event.preventDefault();
        event.stopPropagation();
        const next = group.entries[moves[event.key]];
        select(group, next.label, true);
        next.tab.focus();
    }

    // Shows the note of `entry` under its tab, within the width of the group.
    function openNote(group, entry) {
        if (!entry.note || group.dismissed === entry) {
            return;
        }
        closeNote(group);
        const note = entry.note;
        note.classList.add("tab-note-open");
        const room = group.root.clientWidth - note.offsetWidth;
        note.style.left = `${Math.max(0, Math.min(entry.tab.offsetLeft, room))}px`;
        note.style.top = `${group.list.offsetTop + group.list.offsetHeight + 6}px`;
        group.open = entry;
    }

    function closeNote(group) {
        clearTimeout(group.timer);
        if (group.open) {
            group.open.note.classList.remove("tab-note-open");
            group.open = null;
        }
    }

    // The note opens after a short rest on the tab, stays while the pointer is on the tab or on the note, and goes
    // away on Escape or once the tab has been chosen, so that it never covers the panel a reader is working in.
    function attachNote(group, entry, text) {
        const note = document.createElement("div");
        note.className = "tab-note";
        note.id = `tabnote-${entry.tab.id}`;
        note.setAttribute("role", "tooltip");
        note.textContent = text;
        entry.note = note;
        entry.tab.setAttribute("aria-describedby", note.id);
        const later = (action, delay) => {
            clearTimeout(group.timer);
            group.timer = setTimeout(action, delay);
        };
        entry.tab.addEventListener("mouseenter", () => later(() => openNote(group, entry), NOTE_DELAY));
        entry.tab.addEventListener("mouseleave", () => {
            group.dismissed = null;
            later(() => closeNote(group), 150);
        });
        note.addEventListener("mouseenter", () => clearTimeout(group.timer));
        note.addEventListener("mouseleave", () => later(() => closeNote(group), 150));
        entry.tab.addEventListener("focus", () => {
            if (entry.tab.matches(":focus-visible")) {
                openNote(group, entry);
            }
        });
        entry.tab.addEventListener("blur", () => {
            group.dismissed = null;
            closeNote(group);
        });
        entry.tab.addEventListener("click", () => {
            group.dismissed = entry;
            closeNote(group);
        });
        entry.tab.addEventListener("keydown", (event) => {
            if (event.key === "Escape" && group.open) {
                event.stopPropagation();
                closeNote(group);
            }
        });
    }

    function build(root, index) {
        const headings = Array.from(root.children).filter((child) => /^H[1-6]$/.test(child.tagName));
        if (headings.length < 2) {
            return;
        }
        const key = root.dataset.tabsKey || "";
        const group = { key, root, entries: [], list: document.createElement("div"), open: null, dismissed: null };
        group.list.className = "tab-list";
        group.list.setAttribute("role", "tablist");
        group.list.setAttribute("aria-label", key ? key.charAt(0).toUpperCase() + key.slice(1) : "Alternatives");

        for (const heading of headings) {
            const label = heading.textContent.trim();
            const identifier = heading.id || `tabs-${index}-${group.entries.length}`;
            const panel = document.createElement("div");
            panel.className = "tab-panel";
            panel.id = `tabpanel-${identifier}`;
            panel.setAttribute("role", "tabpanel");
            panel.setAttribute("aria-labelledby", `tab-${identifier}`);
            panel.tabIndex = 0;
            let node = heading.nextSibling;
            heading.after(panel);
            while (node && !headings.includes(node)) {
                const next = node.nextSibling;
                panel.appendChild(node);
                node = next;
            }
            // The tab now names the panel. The heading stays in place for print and as the target of links to it,
            // out of sight and out of the reading order. mdBook lists a heading in the sidebar only when it wraps
            // a link to itself, and builds that list after this script runs. Taking the link out keeps the tabs a
            // local choice on the page and not part of the chapter outline.
            heading.classList.add("tab-heading");
            heading.setAttribute("aria-hidden", "true");
            heading.textContent = label;

            const tab = document.createElement("button");
            tab.type = "button";
            tab.id = `tab-${identifier}`;
            tab.textContent = label;
            tab.setAttribute("role", "tab");
            tab.setAttribute("aria-controls", panel.id);
            const entry = { label, heading, panel, tab };
            tab.addEventListener("click", () => select(group, label, true));
            tab.addEventListener("keydown", (event) => onKeydown(group, event));
            group.list.appendChild(tab);
            group.entries.push(entry);
            const text = (TAB_NOTES[key] || {})[label];
            if (text) {
                attachNote(group, entry, text);
            }
        }

        root.insertBefore(group.list, root.firstChild);
        for (const entry of group.entries) {
            if (entry.note) {
                group.list.after(entry.note);
            }
        }
        root.classList.add("tabs-enhanced");
        if (!show(group, key ? stored(key) : null)) {
            show(group, group.entries[0].label);
        }
        groups.push(group);
    }

    // Opens the panel that the current URL fragment names, or that holds its target, and brings the target into
    // view. The tab list stands in for a heading, which is out of sight.
    function openFragment() {
        let target = null;
        try {
            target = document.getElementById(decodeURIComponent(window.location.hash.slice(1)));
        } catch (error) {
            return;
        }
        if (!target) {
            return;
        }
        for (const group of groups) {
            const entry = group.entries.find(
                (candidate) => candidate.heading === target || candidate.panel.contains(target),
            );
            if (entry) {
                select(group, entry.label, false);
                (entry.heading === target ? group.list : target).scrollIntoView();
            }
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Rust highlighting
    //
    // mdBook bundles highlight.js 10.1, whose Rust grammar marks keywords, literals, attributes and a fixed list of
    // standard names. It leaves other type names, calls and macros plain. This pass runs after it and marks those in
    // the text that the highlighter left outside every string, comment and attribute. It never changes the text of a
    // block, so copying is unaffected.
    // ---------------------------------------------------------------------------------------------------------------

    const RUST_TOKEN = /\b[A-Z][A-Za-z0-9]*\b|\b[a-z_][a-z0-9_]*!(?=\s*[(\[{])|\b[a-z_][a-z0-9_]*(?=\s*\(|::<)/g;

    function tokenClass(token) {
        if (token.endsWith("!")) {
            return "hljs-built_in";
        }
        if (/^[A-Z]/.test(token)) {
            // A name in capitals with no lowercase letter is a constant, unless it is one letter, which is how type
            // parameters are written.
            return token.length === 1 || /[a-z]/.test(token) ? "hljs-type" : "hljs-literal";
        }
        return "hljs-title";
    }

    function refine(text) {
        const fragment = document.createDocumentFragment();
        let position = 0;
        for (const match of text.data.matchAll(RUST_TOKEN)) {
            fragment.append(text.data.slice(position, match.index));
            const span = document.createElement("span");
            span.className = tokenClass(match[0]);
            span.textContent = match[0];
            fragment.append(span);
            position = match.index + match[0].length;
        }
        if (position > 0) {
            fragment.append(text.data.slice(position));
            text.replaceWith(fragment);
        }
    }

    for (const code of document.querySelectorAll("pre > code.language-rust.hljs")) {
        // The highlighter gives standard types such as `Result` and `f32` the class it gives macros. Types get the
        // type class, so that every type on the page has one color.
        for (const span of code.querySelectorAll(".hljs-built_in")) {
            if (!span.textContent.endsWith("!")) {
                span.className = "hljs-type";
            }
        }
        const plain = [];
        const walker = document.createTreeWalker(code, NodeFilter.SHOW_TEXT);
        while (walker.nextNode()) {
            const parent = walker.currentNode.parentElement;
            if (parent === code || parent.matches(".hljs-class, .hljs-function")) {
                plain.push(walker.currentNode);
            }
        }
        plain.forEach(refine);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Examples
    //
    // Leave the code element intact. mdBook copies its inner text and the guide checks it against the program.
    // A replacement for just `main` is an excerpt even though it has an entry point.
    // ---------------------------------------------------------------------------------------------------------------

    function blockLabel(code) {
        if (code.classList.contains("language-rust")) {
            const source = code.textContent;
            return /^use /m.test(source) && /^fn main\(/m.test(source) ? "src/main.rs" : "Rust excerpt";
        }
        if (code.classList.contains("language-toml")) {
            return "Cargo.toml";
        }
        if (code.classList.contains("language-sh")) {
            return "Shell";
        }
        if (code.classList.contains("language-python")) {
            return "Python";
        }
        return "Text";
    }

    for (const button of document.querySelectorAll("main pre .clip-button")) {
        const code = button.closest("pre").querySelector("code");
        const label = document.createElement("span");
        label.textContent = blockLabel(code);
        const wrap = document.createElement("label");
        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        wrap.append(checkbox, "Wrap lines");
        wrap.hidden = true;
        button.before(label, wrap);

        // mdBook writes the result into the button's first child. Keep that node in place.
        button.firstElementChild.setAttribute("role", "status");
        button.append("Copy");
        button.setAttribute("aria-label", `Copy ${label.textContent} to clipboard`);
    }

    // Finish laying out the examples before following an incoming link to a tab.
    Array.from(document.querySelectorAll("div.tabs")).forEach(build);
    if (groups.length > 0) {
        openFragment();
        window.addEventListener("hashchange", openFragment);
    }

    // Give wide tables, code and equations a keyboard stop only while they overflow. Opening a tab, expanding
    // a program or resizing the sidebar changes the available width without necessarily resizing the window.
    const scrollables = new ResizeObserver((entries) => {
        for (const { target } of entries) {
            const overflow = target.scrollWidth > target.clientWidth;
            if (overflow) {
                target.tabIndex = 0;
            } else {
                target.removeAttribute("tabindex");
            }
            if (target.classList.contains("table-wrapper")) {
                // Leave at least half the width for the remaining cells and keep focused links clear of the label.
                const width = target.querySelector("th")?.offsetWidth || 0;
                const pin = overflow && width > 0 && width <= target.clientWidth / 2;
                target.classList.toggle("pinned", pin);
                target.style.scrollPaddingInlineStart = pin ? `${width}px` : "";
            } else if (target.tagName === "CODE") {
                // Keep the option to undo wrapping even when all the lines now fit.
                const wrap = target.parentElement.querySelector(".buttons label");
                if (wrap) {
                    wrap.hidden = !overflow && !wrap.control.checked;
                }
            }
        }
    });
    for (const block of document.querySelectorAll("main .table-wrapper, main .katex-display, main pre > code")) {
        scrollables.observe(block);
        // Keep mdBook's chapter shortcuts from taking over horizontal scrolling.
        block.addEventListener("keydown", (event) => {
            if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && block.scrollWidth > block.clientWidth) {
                event.stopPropagation();
            }
        });
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Sidebar
    // ---------------------------------------------------------------------------------------------------------------

    const sidebar = document.querySelector("#mdbook-sidebar .sidebar-scrollbox");
    const toggle = document.getElementById("mdbook-sidebar-toggle");
    if (sidebar && toggle) {
        // mdBook uses a label for a hidden checkbox. Keep its click handler in charge of the visibility and ARIA
        // state, and let keyboard users reach the current chapter directly when they open the sidebar.
        toggle.setAttribute("role", "button");
        toggle.tabIndex = 0;
        toggle.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                toggle.click();
                if (toggle.getAttribute("aria-expanded") === "true") {
                    sidebar.querySelector("a.active")?.focus();
                }
            }
        });
        sidebar.addEventListener("keydown", (event) => {
            if (event.key === "Escape") {
                toggle.focus();
                toggle.click();
            }
        });

        // Below mdBook's 620px breakpoint the open sidebar pushes the chapter off screen. Links within the
        // chapter do not reload the page, so the usual initialization that closes the sidebar never runs.
        const narrow = window.matchMedia("(max-width: 619px)");
        function closeOverlay() {
            if (narrow.matches && toggle.getAttribute("aria-expanded") === "true") {
                toggle.click();
            }
        }
        narrow.addEventListener("change", closeOverlay);
        sidebar.addEventListener("click", (event) => {
            if (event.target.closest("a.header-in-summary") && !event.metaKey && !event.ctrlKey && !event.shiftKey) {
                closeOverlay();
            }
        });
    }

    const guideScript = document.currentScript;
    if (sidebar && guideScript) {
        // The logo sits beside this script in `theme/`, which gives the right address on a page at any depth.
        const link = document.createElement("a");
        link.className = "sidebar-logo";
        link.href = new URL("../index.html", guideScript.src).href;
        const image = document.createElement("img");
        image.src = new URL("logos/ryft.svg", guideScript.src).href;
        image.alt = "Ryft";
        image.width = 150;
        image.height = 62;
        link.appendChild(image);
        sidebar.insertBefore(link, sidebar.firstChild);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Versions
    //
    // Every book of the site has a `revision.json` at its root that names the path it is deployed at, and a released
    // book also names its version. The deployment writes `versions.json` and `versions.html` at the root of the
    // development book, one level above each released book. The menu bar then offers every book, and each entry leads
    // to the chapter that is open when that book has it and to the book's row of `versions.html` otherwise. The entries
    // are plain links behind a disclosure button, so they work by keyboard and open in a new tab like any link. Without
    // the manifest, or with no released book in it, the menu bar stays as it is. The entry page of the development
    // book links to `versions.html` for readers without this script.
    // ---------------------------------------------------------------------------------------------------------------

    const VERSIONS_SCHEMA = 1;

    async function readJson(url) {
        try {
            const response = await fetch(url, { cache: "no-cache" });
            return response.ok ? await response.json() : null;
        } catch (error) {
            return null;
        }
    }

    // Returns the page of the open chapter relative to the root of its book, as the chapter lists of the manifest
    // name it, or an empty string when the page is not inside the book.
    function chapterPage(siteRoot) {
        const path = decodeURI(window.location.pathname);
        if (!path.startsWith(siteRoot)) {
            return "";
        }
        const page = path.slice(siteRoot.length);
        return page === "" || page.endsWith("/") ? `${page}index.html` : page;
    }

    // Returns where an entry of the selector leads: the same chapter in `book` when it has it, and otherwise the row
    // of `book` in the index of versions.
    function versionTarget(book, page, index) {
        if (page && Array.isArray(book.chapters) && book.chapters.includes(page)) {
            return new URL(page, new URL(book.path, window.location.href)).href;
        }
        return `${index}#${book.anchor}`;
    }

    function closeVersions(menu, focus) {
        if (menu.toggle.getAttribute("aria-expanded") === "true") {
            menu.toggle.setAttribute("aria-expanded", "false");
            menu.list.hidden = true;
            if (focus) {
                menu.toggle.focus();
            }
        }
    }

    async function addVersionSelector(root) {
        const revision = await readJson(new URL("revision.json", root));
        if (!revision || typeof revision.site_root !== "string") {
            return;
        }
        const developmentRoot = new URL(revision.version ? "../" : "./", root);
        const manifest = await readJson(new URL("versions.json", developmentRoot));
        if (!manifest || manifest.schema !== VERSIONS_SCHEMA || !Array.isArray(manifest.versions)) {
            return;
        }
        const buttons = document.querySelector("#mdbook-menu-bar .right-buttons");
        if (manifest.versions.length === 0 || !manifest.development || !buttons) {
            return;
        }

        const books = [{ ...manifest.development, label: "Development", anchor: "development" }].concat(
            manifest.versions.map((version) => ({ ...version, label: version.version, anchor: version.tag })),
        );
        const current = books.find((book) => (revision.version ? book.version === revision.version : !book.version));
        const page = chapterPage(revision.site_root);
        const index = new URL("versions.html", developmentRoot).href;

        const container = document.createElement("div");
        container.className = "version-menu";
        const toggle = document.createElement("button");
        toggle.type = "button";
        toggle.className = "version-toggle";
        toggle.id = "guide-version-toggle";
        toggle.textContent = current ? current.label : "Versions";
        toggle.title = "Choose the version of this guide";
        toggle.setAttribute("aria-label", `Version of this guide: ${toggle.textContent}`);
        toggle.setAttribute("aria-expanded", "false");
        toggle.setAttribute("aria-controls", "guide-version-list");
        const list = document.createElement("ul");
        list.className = "version-list";
        list.id = "guide-version-list";
        list.setAttribute("aria-labelledby", toggle.id);
        list.hidden = true;
        for (const book of books) {
            const item = document.createElement("li");
            const link = document.createElement("a");
            link.href = versionTarget(book, page, index);
            link.textContent = book.label;
            if (book === current) {
                link.setAttribute("aria-current", "page");
            }
            item.appendChild(link);
            list.appendChild(item);
        }
        container.append(toggle, list);
        buttons.insertBefore(container, buttons.firstChild);

        const menu = { toggle, list };
        toggle.addEventListener("click", () => {
            const open = toggle.getAttribute("aria-expanded") !== "true";
            toggle.setAttribute("aria-expanded", String(open));
            list.hidden = !open;
            if (open) {
                (list.querySelector("[aria-current]") || list.querySelector("a")).focus();
            }
        });
        container.addEventListener("keydown", (event) => {
            const links = Array.from(list.querySelectorAll("a"));
            const position = links.indexOf(document.activeElement);
            if (event.key === "Escape") {
                event.stopPropagation();
                closeVersions(menu, true);
            } else if ((event.key === "ArrowDown" || event.key === "ArrowUp") && position >= 0) {
                event.preventDefault();
                event.stopPropagation();
                const step = event.key === "ArrowDown" ? 1 : links.length - 1;
                links[(position + step) % links.length].focus();
            }
        });
        // The list closes when the focus moves to another element or a click lands elsewhere. A focus that moves to no
        // element is left alone, because Safari focuses no link on a click and the click must still reach the link.
        container.addEventListener("focusout", (event) => {
            if (event.relatedTarget && !container.contains(event.relatedTarget)) {
                closeVersions(menu, false);
            }
        });
        document.addEventListener("click", (event) => {
            if (!container.contains(event.target)) {
                closeVersions(menu, false);
            }
        });
    }

    if (guideScript) {
        // The script sits in `theme/` under the root of its book.
        addVersionSelector(new URL("../", guideScript.src));
    }
})();

/*
 * Asks before a page with unsaved changes is left.
 *
 * A page says what it can lose with unsavedGuard.add({dirty, save, note}), or
 * unsavedGuard.track(ids, save) for a few fields that have no tracking of their
 * own. Following a link then offers to save, to leave anyway, or to stay. Closing
 * the tab, reloading and the Back button can only get the browser's own question.
 */
(function (global) {
  'use strict';

  // Whether following this link takes the reader off the page in this tab.
  function leavesPage(link, event, here) {
    if (event.defaultPrevented || event.button !== 0) return false;
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return false;
    if (link.target && link.target !== '_self') return false;
    if (link.download) return false;
    if (!/^https?:$/.test(link.protocol)) return false;
    // Only the part after # differs: the same page, scrolled.
    return !(/#/.test(link.href) && link.origin + link.pathname + link.search === here.origin + here.pathname + here.search);
  }

  function createGuard() {
    var watched = [];

    function unsaved() {
      return watched.filter(function (w) { return w.dirty(); });
    }

    return {
      unsaved: unsaved,
      add: function (watch) { watched.push(watch); },
      // Saves everything unsaved. True when nothing is left: a save that was refused
      // leaves its changes unsaved and has already said why on the page.
      saveAll: async function () {
        var todo = unsaved();
        for (var i = 0; i < todo.length; i++) await todo[i].save();
        return unsaved().length === 0;
      },
    };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { leavesPage: leavesPage, createGuard: createGuard };
    return;
  }

  var guard = createGuard();
  var leaving = false;
  var dialog = null;

  // Fields without tracking of their own. Only what a person typed or picked counts,
  // not a page filling itself in. Call clean() once they are saved.
  guard.track = function (ids, save) {
    var dirty = false;
    function changed(event) {
      if (event.isTrusted && ids.indexOf(event.target.id) !== -1) dirty = true;
    }
    document.addEventListener('input', changed);
    document.addEventListener('change', changed);
    guard.add({ dirty: function () { return dirty; }, save: save });
    return { clean: function () { dirty = false; } };
  };

  function button(text, className, onClick) {
    var el = document.createElement('button');
    el.type = 'button';
    el.className = className;
    el.textContent = text;
    el.addEventListener('click', onClick);
    return el;
  }

  function ask(href) {
    if (dialog) dialog.remove();
    dialog = document.createElement('dialog');
    dialog.className = 'leave-dialog';
    dialog.setAttribute('aria-labelledby', 'leave-title');
    var title = document.createElement('h2');
    title.id = 'leave-title';
    title.textContent = 'Save your changes?';
    var text = document.createElement('p');
    text.textContent = ['You changed something on this page and have not saved it.']
      .concat(guard.unsaved().map(function (w) { return w.note; }).filter(Boolean)).join(' ');
    var buttons = document.createElement('div');
    buttons.className = 'leave-buttons';

    function go() {
      leaving = true;
      global.location.href = href;
    }
    var save = button('Save and leave', 'btn-save', async function () {
      buttons.querySelectorAll('button').forEach(function (b) { b.disabled = true; });
      save.textContent = 'Saving…';
      var saved = false;
      try { saved = await guard.saveAll(); } catch (e) { console.error('Saving before leaving failed:', e); }
      if (saved) go(); else dialog.close();
    });
    buttons.append(button('Stay on this page', 'leave-other', function () { dialog.close(); }),
                   button("Don't save", 'leave-other', go), save);
    dialog.append(title, text, buttons);
    document.body.appendChild(dialog);
    dialog.showModal();
    save.focus();
  }

  document.addEventListener('click', function (event) {
    var link = event.target.closest && event.target.closest('a[href]');
    if (!link || leaving || !leavesPage(link, event, global.location) || !guard.unsaved().length) return;
    event.preventDefault();
    ask(link.href);
  });

  global.addEventListener('beforeunload', function (event) {
    if (leaving || !guard.unsaved().length) return;
    event.preventDefault();
    event.returnValue = '';  // what older browsers go by
  });

  // Back to this page from the browser's memory: it is being used again.
  global.addEventListener('pageshow', function () { leaving = false; });

  global.unsavedGuard = guard;
})(typeof window !== 'undefined' ? window : this);

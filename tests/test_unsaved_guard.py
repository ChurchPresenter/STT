"""static/unsaved-guard.js: leaving a page with unsaved changes asks first."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from template_source import page_source

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "static" / "unsaved-guard.js"
PAGES = {p.name: page_source(p) for p in (REPO / "templates").glob("*.html")}

HARNESS = r"""
const assert = require('assert');
const { leavesPage, createGuard } = require(process.argv[1]);
const here = new URL('http://stt.local/live-settings?tab=1');
const link = (href, more = {}) => {
  const u = new URL(href, here);
  return { href: u.href, protocol: u.protocol, origin: u.origin, pathname: u.pathname, search: u.search, hash: u.hash,
           target: '', download: '', ...more };
};
const click = { button: 0 };

assert(leavesPage(link('/translation'), click, here));
assert(leavesPage(link('/live-settings?tab=1'), click, here), 'the same link again reloads the page');
assert(leavesPage(link('https://example.com/'), click, here));
assert(!leavesPage(link('#main-content'), click, here), 'the skip link');
assert(!leavesPage(link('#'), click, here));
assert(!leavesPage(link('/translation', { target: '_blank' }), click, here));
assert(!leavesPage(link('/file.srt', { download: 'file.srt' }), click, here));
assert(!leavesPage(link('mailto:someone@example.com'), click, here));
for (const other of [{ ctrlKey: true }, { metaKey: true }, { shiftKey: true }, { button: 1 }, { defaultPrevented: true }]) {
  assert(!leavesPage(link('/translation'), { ...click, ...other }, here));
}

(async () => {
  const guard = createGuard(), calls = [], state = { a: true, b: false, c: true };
  for (const name of ['a', 'b', 'c']) {
    guard.add({ dirty: () => state[name], save: async () => { calls.push(name); if (name === 'a') state.a = false; } });
  }
  assert.strictEqual(await guard.saveAll(), false, 'c was refused, so its changes are still unsaved');
  assert.deepStrictEqual(calls, ['a', 'c'], 'only what changed is saved');
  state.c = false;
  assert.strictEqual(await guard.saveAll(), true);
  assert.strictEqual(calls.length, 2);
})().catch(e => { console.error(e); process.exit(1); });
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run JavaScript")
def test_what_counts_as_leaving_and_what_gets_saved():
    result = subprocess.run(["node", "-e", HARNESS, str(SCRIPT)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_every_page_that_shows_unsaved_changes_asks_before_it_is_left():
    with_bar = {name for name, page in PAGES.items() if 'id="unsaved-bar"' in page}
    assert len(with_bar) >= 5
    for name in with_bar | {"file.html", "file-manager.html"}:
        assert re.search(r"unsavedGuard\.(add|track)\(", PAGES[name]), name
        assert '{% extends "base.html" %}' in PAGES[name], f"{name} does not load the guard"


def test_the_fields_that_are_tracked_exist():
    for name, page in PAGES.items():
        for ids in re.findall(r"unsavedGuard\.track\(\s*\[(.*?)\]", page, re.S):
            for field in re.findall(r"'([^']+)'", ids):
                assert f'id="{field}"' in page, f"{name}: {field}"

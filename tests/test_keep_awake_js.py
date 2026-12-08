"""static/keep-awake.js: the button must never claim a screen is held on when it is not."""

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "static" / "keep-awake.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="node is needed to run JavaScript")

HARNESS = r"""
const assert = require('assert');
const { createKeepAwake, STORAGE_KEY } = require(process.argv[1]);
const tick = () => new Promise(resolve => setImmediate(resolve));

function target() {
  const handlers = {};
  return {
    addEventListener: (name, fn) => (handlers[name] = handlers[name] || []).push(fn),
    fire: name => (handlers[name] || []).forEach(fn => fn()),
  };
}

function setup({ native = false, remembered = null, refuse = false, forced = false } = {}) {
  const seen = { shown: [], plays: 0, locks: [], stored: remembered };
  const doc = Object.assign(target(), { visibilityState: 'visible' });
  const video = target();
  class NoSleep {
    constructor() { this.noSleepVideo = video; }
    enable() { seen.plays++; return refuse ? Promise.reject(new Error('no tap')) : Promise.resolve(); }
    disable() { video.fire('pause'); }
  }
  const wakeLock = {
    request: () => {
      const sentinel = target();
      sentinel.release = () => sentinel.fire('release');
      seen.locks.push(sentinel);
      return Promise.resolve(sentinel);
    },
  };
  const controller = createKeepAwake({
    navigator: native ? { wakeLock } : {},
    document: doc,
    storage: { getItem: () => seen.stored, setItem: (key, value) => { assert.strictEqual(key, STORAGE_KEY); seen.stored = value; } },
    NoSleep,
    forced,
    onChange: on => seen.shown.push(on),
    warn: () => {},
  });
  return { controller, seen, doc, video };
}

(async () => {
  for (const native of [false, true]) {
    const { controller, seen } = setup({ native });
    controller.resume();
    await tick();
    assert.strictEqual(controller.isActive(), false, 'off until asked');
    controller.toggle();
    await tick();
    assert.strictEqual(controller.isActive(), true);
    assert.strictEqual(seen.stored, '1');
    controller.toggle();
    await tick();
    assert.strictEqual(controller.isActive(), false);
    assert.strictEqual(seen.stored, '0');
    assert.strictEqual(seen.plays, native ? 0 : 1, 'the video is only for pages without wake lock');
  }

  {
    const { controller, seen } = setup({ remembered: '1', refuse: true });
    controller.resume();
    await tick();
    assert.strictEqual(controller.isActive(), false);
    assert.deepStrictEqual(seen.shown, []);
    controller.toggle();  // a button reading "off" asks again, it does not forget
    await tick();
    assert.strictEqual(seen.stored, '1');
    assert.strictEqual(seen.plays, 2);
  }

  {
    const { controller, seen } = setup({ forced: true, remembered: '0' });
    controller.resume();  // no tap needed where the browser allows it
    await tick();
    assert.strictEqual(controller.isActive(), true);
    assert.strictEqual(seen.stored, '0', "a link does not overwrite the phone's own choice");
  }

  {
    const { controller, seen, doc } = setup({ native: true });
    controller.toggle();
    await tick();
    doc.visibilityState = 'hidden';
    seen.locks[0].release();
    assert.strictEqual(controller.isActive(), false);
    doc.visibilityState = 'visible';
    doc.fire('visibilitychange');
    await tick();
    assert.strictEqual(controller.isActive(), true);
    assert.strictEqual(seen.locks.length, 2);
  }

  {
    const { controller, video, doc } = setup();
    controller.toggle();
    await tick();
    video.fire('pause');  // the phone stopped it
    assert.strictEqual(controller.isActive(), false);
    doc.fire('visibilitychange');
    await tick();
    assert.strictEqual(controller.isActive(), true);
  }

  {
    const { controller, seen } = setup({ native: true });
    controller.toggle();
    controller.toggle();  // second tap before the lock is granted: still reads "off", so still "on"
    await tick();
    assert.strictEqual(controller.isActive(), true);
    assert.strictEqual(seen.locks.length, 1);
  }
})().catch(err => { console.error(err); process.exit(1); });
"""


def test_keep_awake_behaviour():
    result = subprocess.run(["node", "-e", HARNESS, str(SCRIPT)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr

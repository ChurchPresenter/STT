"""static/follow-profile.js: which open screens move when a profile changes."""

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "static" / "follow-profile.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="node is needed to run JavaScript")

HARNESS = r"""
const assert = require('assert');
const { shortLink, nextLocation } = require(process.argv[1]);
const page = '?fontSize=30&follow=%2Fprofile%2FDefault&rev=aaa';
const changed = '?fontSize=40&follow=%2Fprofile%2FDefault&rev=bbb';

assert.strictEqual(shortLink(page), '/profile/Default');
assert.strictEqual(shortLink(''), '/');
assert.strictEqual(shortLink('?fontSize=30'), null, 'a hand-built URL follows nothing');
assert.strictEqual(shortLink('?follow=https%3A%2F%2Fexample.com'), null);
assert.strictEqual(shortLink('?follow=%2F%2Fexample.com'), null);

assert.strictEqual(nextLocation(page, changed), '/' + changed);
assert.strictEqual(nextLocation(page, page), null);
assert.strictEqual(nextLocation(page.replace('30', '52'), page), null, 'a font tap is not a change');
assert.strictEqual(nextLocation(page, '?follow=%2F&rev=ccc'), null, 'deleted profile: stay put');
assert.strictEqual(nextLocation('?fontSize=30', changed), null);
assert.strictEqual(nextLocation('', '?follow=%2F&rev=ccc'), '/?follow=%2F&rev=ccc', 'a root profile was set');
assert.strictEqual(nextLocation('', ''), null);
"""


def test_follow_profile_behaviour():
    result = subprocess.run(["node", "-e", HARNESS, str(SCRIPT)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr

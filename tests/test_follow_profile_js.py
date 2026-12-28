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
const { following, moved } = require(process.argv[1]);
const page = { follow: '/profile/Default', rev: 'aaa', query: 'fontSize=30' };
const own = { follow: '/profile/Default', rev: 'aaa' };

assert.deepStrictEqual(following(page, ''), own);
assert.deepStrictEqual(following(null, '?fontSize=30&follow=%2Fprofile%2FDefault&rev=aaa'), own);
assert.deepStrictEqual(following(null, ''), { follow: '/', rev: '' });
assert.strictEqual(following(null, '?fontSize=30'), null, 'a hand-built address follows nothing');
assert.strictEqual(following(null, '?follow=https%3A%2F%2Fexample.com'), null);
assert.strictEqual(following(null, '?follow=%2F%2Fexample.com'), null);

assert.strictEqual(moved(own, '/profile/Default', 'bbb'), true);
assert.strictEqual(moved(own, '/profile/Default', 'aaa'), false);
assert.strictEqual(moved(own, '/', 'ccc'), false, 'deleted profile: stay put');
assert.strictEqual(moved({ follow: '/', rev: 'aaa' }, '/', null), false, 'no root profile any more: stay put');
assert.strictEqual(moved({ follow: '/', rev: '' }, '/', 'ccc'), true, 'a root profile was set');
"""


def test_follow_profile_behaviour():
    result = subprocess.run(["node", "-e", HARNESS, str(SCRIPT)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr

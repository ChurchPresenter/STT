/*
 * Keeps an open caption screen in step with the profile it was opened from.
 *
 * Opened from /profile/<name> or the bare /, the page carries follow= and rev=
 * (stt/url_profiles.py). When the server says profiles changed, or after a
 * reconnect, ask that short link where it leads now and go there if rev moved.
 * A hand-built URL has neither and is never touched. rev, not the whole query,
 * is compared so a viewer's own font-size taps do not count as a change.
 */
(function (global) {
  'use strict';

  var SHORT_LINK = /^\/(profile\/[A-Za-z0-9_\-%]+)?$/;

  // The short link this page follows, or null.
  function shortLink(search) {
    if (!search || search === '?') return '/';  // bare "/" with no root profile yet
    var follow = new URLSearchParams(search).get('follow');
    return follow && SHORT_LINK.test(follow) ? follow : null;
  }

  // Where to go, given where the short link resolves to now; null to stay.
  function nextLocation(search, resolvedSearch) {
    var follow = shortLink(search);
    var now = new URLSearchParams(resolvedSearch);
    // A deleted profile falls back to the root view: leave the screen as it is.
    if (!follow || !now.get('rev') || now.get('follow') !== follow) return null;
    if (now.get('rev') === new URLSearchParams(search).get('rev')) return null;
    return '/' + resolvedSearch;
  }

  function followProfile(socket) {
    var loaded = global.location.search;
    var follow = shortLink(loaded);
    if (!follow) return;

    function check() {
      global.fetch(follow, { cache: 'no-store' }).then(function (response) {
        if (!response.ok) return;
        var target = nextLocation(loaded, new URL(response.url).search);
        if (target) global.location.replace(target);
      }).catch(function () { /* the next reconnect asks again */ });
    }

    socket.on('profiles_changed', check);
    socket.on('connect', check);
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { shortLink: shortLink, nextLocation: nextLocation };
  } else {
    global.followProfile = followProfile;
  }
})(typeof window !== 'undefined' ? window : this);

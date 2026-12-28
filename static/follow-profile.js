/*
 * Keeps an open caption screen in step with the profile it was opened from.
 *
 * The page at / or /profile/<name> is given that link and its settings' revision
 * (window.profilePage, stt/url_profiles.py). When the server says profiles
 * changed, or after a reconnect, ask the link for its revision now and open it
 * again if that moved. An address with follow= and rev= in it, as those links
 * used to redirect to, is followed the same way; one built by hand has neither
 * and is never touched.
 */
(function (global) {
  'use strict';

  var SHORT_LINK = /^\/(profile\/[A-Za-z0-9_\-%]+)?$/;

  // What this page follows, {follow, rev}, or null.
  function following(profile, search) {
    if (profile) return { follow: profile.follow, rev: profile.rev };
    if (!search || search === '?') return { follow: '/', rev: '' };  // bare "/" with no root profile yet
    var params = new URLSearchParams(search);
    var follow = params.get('follow');
    return follow && SHORT_LINK.test(follow) ? { follow: follow, rev: params.get('rev') || '' } : null;
  }

  // Whether to open the link again, given where it led and the revision there.
  function moved(page, resolvedPath, rev) {
    // A deleted profile leads to the root view or has no revision: leave the screen as it is.
    return !!rev && resolvedPath === page.follow && rev !== page.rev;
  }

  function followProfile(socket) {
    var page = following(global.profilePage, global.location.search);
    if (!page) return;

    function check() {
      global.fetch(page.follow, { cache: 'no-store' }).then(function (response) {
        if (!response.ok) return;
        if (moved(page, new URL(response.url).pathname, response.headers.get('X-Profile-Revision'))) {
          global.location.replace(page.follow);
        }
      }).catch(function () { /* the next reconnect asks again */ });
    }

    socket.on('profiles_changed', check);
    socket.on('connect', check);
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { following: following, moved: moved };
  } else {
    global.followProfile = followProfile;
  }
})(typeof window !== 'undefined' ? window : this);

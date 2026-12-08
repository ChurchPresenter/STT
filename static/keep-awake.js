/*
 * "Keep screen on" for phones reading the captions.
 *
 * HTTPS pages have the Screen Wake Lock API. Plain http:// on the local network
 * does not, so there NoSleep.js (static/nosleep.min.js) plays a tiny looping
 * video instead. Either one usually has to be started by a tap.
 *
 * URL parameter keepAwake: absent = a button on touch devices, remembered per
 * phone; "true" = on without being asked (any tap starts it where the browser
 * insists on one); "false" = nothing.
 *
 * `wanted` is what the viewer asked for; `active` is what the phone is actually
 * doing. The button shows `active`, so it never claims a screen is being held on
 * when the browser refused.
 */
(function (global) {
  'use strict';

  var STORAGE_KEY = 'stt.keepScreenOn';

  function createKeepAwake(env) {
    var nav = env.navigator;
    var doc = env.document;
    var wanted = false;
    var active = false;
    var pending = false;
    var lock = null;
    var video = null;

    if (env.forced) {
      wanted = true;
    } else {
      try { wanted = env.storage.getItem(STORAGE_KEY) === '1'; } catch (e) { /* private mode */ }
    }

    function remember() {
      if (env.forced) return;  // the link decides; leave the phone's own choice alone
      try { env.storage.setItem(STORAGE_KEY, wanted ? '1' : '0'); } catch (e) { /* private mode */ }
    }

    function setActive(value) {
      if (active === value) return;
      active = value;
      env.onChange(active);
    }

    function acquire() {
      if (nav.wakeLock) {
        return nav.wakeLock.request('screen').then(function (sentinel) {
          lock = sentinel;
          // The browser drops the lock by itself when the page is hidden.
          sentinel.addEventListener('release', function () {
            if (lock !== sentinel) return;
            lock = null;
            setActive(false);
          });
        });
      }
      if (!video) {
        video = new env.NoSleep();
        if (video.noSleepVideo) {
          video.noSleepVideo.addEventListener('pause', function () { setActive(false); });
        }
      }
      // Called directly, not from a .then(): play() has to run inside the tap.
      return video.enable();
    }

    function release() {
      if (lock) {
        var sentinel = lock;
        lock = null;
        sentinel.release();
      }
      if (video) video.disable();
      setActive(false);
    }

    function start() {
      if (pending || active) return;
      pending = true;
      var request;
      try {
        request = acquire();
      } catch (e) {
        request = Promise.reject(e);
      }
      request.then(function () {
        pending = false;
        setActive(true);
      }, function (err) {
        pending = false;
        setActive(false);
        env.warn('[KEEP-AWAKE] ' + (err && err.message ? err.message : err));
      });
    }

    doc.addEventListener('visibilitychange', function () {
      if (doc.visibilityState === 'visible' && wanted) start();
    });

    return {
      isActive: function () { return active; },
      // Tapping a button that reads "off" turns it on, even if it was
      // remembered as wanted and the browser has not allowed it yet.
      toggle: function () {
        wanted = !active;
        remember();
        if (wanted) start();
        else release();
      },
      // For any other tap on the page: a remembered choice resumes on it.
      resume: function () {
        if (wanted) start();
      }
    };
  }

  function mountKeepAwake(setting, showMenu) {
    var forced = setting === 'true';
    if (setting === 'false' || (!forced && !showMenu)) return;
    var touch = !!global.matchMedia && global.matchMedia('(pointer: coarse)').matches;
    // Without the parameter, mice and projector PCs get nothing at all.
    if (!forced && !touch) return;
    var button = document.getElementById('keep-awake-btn');
    if (!button) return;

    var storage;
    try { storage = global.localStorage; } catch (e) { storage = null; }

    function render(on) {
      button.classList.toggle('on', on);
      button.setAttribute('aria-pressed', on ? 'true' : 'false');
      if (forced) {
        // Only a hint, and only while a phone still needs that one tap.
        button.querySelector('.keep-awake-label').textContent = 'Tap to keep screen on';
        button.classList.toggle('visible', touch && !on);
      } else {
        button.querySelector('.keep-awake-label').textContent = on ? 'Screen stays on' : 'Keep screen on';
        button.classList.add('visible');
      }
    }

    var controller = createKeepAwake({
      navigator: global.navigator,
      document: document,
      storage: storage,
      forced: forced,
      NoSleep: global.NoSleep,
      onChange: render,
      warn: function (message) { console.warn(message); }
    });

    function onPageTap(event) {
      if (button.contains(event.target)) return;
      controller.resume();
    }

    button.addEventListener('click', controller.toggle);
    // touchend as well: iOS Safari does not reliably deliver click to a document
    // for taps on plain text.
    function listenForTaps(doc) {
      doc.addEventListener('click', onPageTap, true);
      doc.addEventListener('touchend', onPageTap, true);
    }
    listenForTaps(document);
    // "both" mode is two same-origin frames covering the page; their taps never
    // reach this document, so listen inside each as it loads.
    Array.prototype.forEach.call(document.querySelectorAll('iframe'), function (frame) {
      frame.addEventListener('load', function () {
        try { listenForTaps(frame.contentDocument); } catch (e) { /* cross-origin */ }
      });
    });

    render(false);
    controller.resume();
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { createKeepAwake: createKeepAwake, STORAGE_KEY: STORAGE_KEY };
  } else {
    global.mountKeepAwake = mountKeepAwake;
  }
})(typeof window !== 'undefined' ? window : this);

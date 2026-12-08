/*
 * "Keep screen on" for phones reading the captions.
 *
 * HTTPS pages have the Screen Wake Lock API. Plain http:// on the local network
 * does not, so there NoSleep.js (static/nosleep.min.js) plays a tiny looping
 * video instead. Either one usually has to be started by a tap.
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

    try { wanted = env.storage.getItem(STORAGE_KEY) === '1'; } catch (e) { /* private mode */ }

    function remember() {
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

  // Adds the button on touch devices. Mice and projector PCs get nothing.
  function mountKeepAwake() {
    if (!global.matchMedia || !global.matchMedia('(pointer: coarse)').matches) return;
    var button = document.getElementById('keep-awake-btn');
    if (!button) return;

    var storage;
    try { storage = global.localStorage; } catch (e) { storage = null; }

    function render(on) {
      button.classList.toggle('on', on);
      button.setAttribute('aria-pressed', on ? 'true' : 'false');
      button.querySelector('.keep-awake-label').textContent = on ? 'Screen stays on' : 'Keep screen on';
    }

    var controller = createKeepAwake({
      navigator: global.navigator,
      document: document,
      storage: storage,
      NoSleep: global.NoSleep,
      onChange: render,
      warn: function (message) { console.warn(message); }
    });

    function onPageTap(event) {
      if (button.contains(event.target)) return;
      controller.resume();
    }

    button.addEventListener('click', controller.toggle);
    document.addEventListener('click', onPageTap, true);
    // "both" mode is two same-origin frames covering the page; their taps never
    // reach this document, so listen inside each as it loads.
    Array.prototype.forEach.call(document.querySelectorAll('iframe'), function (frame) {
      frame.addEventListener('load', function () {
        try { frame.contentDocument.addEventListener('click', onPageTap, true); } catch (e) { /* cross-origin */ }
      });
    });

    render(false);
    button.classList.add('visible');
    controller.resume();
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { createKeepAwake: createKeepAwake, STORAGE_KEY: STORAGE_KEY };
  } else {
    global.mountKeepAwake = mountKeepAwake;
  }
})(typeof window !== 'undefined' ? window : this);

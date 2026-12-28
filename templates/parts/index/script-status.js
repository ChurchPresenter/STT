      // Toast notifications and connection banner removed - status indicators provide all feedback

      // Redirect based on authentication status
      async function redirectBasedOnAuth() {
        try {
          const response = await fetch('/api/auth/status');
          const data = await response.json();

          if (data.success && data.redirect_url) {
            window.location.href = data.redirect_url;
          } else {
            // Fallback to url-builder if auth check fails
            window.location.href = '/url-builder';
          }
        } catch (error) {
          console.error('Auth check failed:', error);
          // Fallback to url-builder on error
          window.location.href = '/url-builder';
        }
      }

      // Real-time Status Updates
      function updateServerStatus(isConnected) {
        const dot = document.getElementById('server-status-dot');
        const text = document.getElementById('server-status-text');

        if (isConnected) {
          dot.classList.add('active');
          dot.classList.remove('inactive');
          text.textContent = 'Server: Online';
        } else {
          dot.classList.add('inactive');
          dot.classList.remove('active');
          text.textContent = 'Server: Offline';
        }
      }

      // Set the empty-state heading to reflect the active mode and running state.
      // While running/starting we're "waiting" for content; when stopped we say so.
      function updateEmptyStateMessage() {
        const heading = document.querySelector('#empty-state h3');
        if (!heading) return;
        const mode = window.displayConfig?.translationMode || 'transcribe';
        if (mode === 'translate' && window.translationEnabled === false) {
          heading.textContent = 'Translation disabled';
        } else if (window.transcriptionIsRunning === false) {
          heading.textContent = mode === 'translate'
            ? 'Translation not running'
            : 'Transcription not running';
        } else {
          heading.textContent = mode === 'translate'
            ? 'Waiting for translation...'
            : 'Waiting for transcription...';
        }
      }

      function updateTranscriptionStatus(status) {
        const dot = document.getElementById('transcription-status-dot');
        const text = document.getElementById('transcription-status-text');

        // Remove all status classes
        dot.classList.remove('active', 'starting', 'inactive', 'error');

        // Handle status parameter - could be boolean (legacy) or string (new)
        if (typeof status === 'boolean') {
          // Legacy boolean support
          if (status) {
            dot.classList.add('active');
            text.textContent = 'Transcription: Running';
            window.transcriptionIsRunning = true;
          } else {
            dot.classList.add('inactive');
            text.textContent = 'Transcription: Stopped';
            window.transcriptionIsRunning = false;
          }
        } else if (typeof status === 'object' && status.status) {
          // New object format with status property
          const statusValue = status.status;
          if (statusValue === 'running') {
            dot.classList.add('active');
            text.textContent = 'Transcription: Running';
            window.transcriptionIsRunning = true;
          } else if (statusValue === 'starting') {
            dot.classList.add('starting');
            // Naming the step turns a long start from "is this stuck?" into
            // "it's loading the model". If it really is stuck, the server's own
            // stalled-start check flips this to 'error' on a later poll.
            const stage = (status.init_stage || '').trim();
            text.textContent = stage
              ? `Transcription: Starting… (${stage})`
              : 'Transcription: Starting...';
            window.transcriptionIsRunning = true; // coming up — still "waiting" for content
          } else if (statusValue === 'stopping') {
            dot.classList.add('starting'); // Use yellow for stopping too
            text.textContent = 'Transcription: Stopping...';
            window.transcriptionIsRunning = false;
          } else if (statusValue === 'error') {
            dot.classList.add('error');
            const errorMsg = status.error || 'Unknown error';
            text.textContent = 'Transcription: Error';
            text.title = errorMsg;
            window.transcriptionIsRunning = false;
          } else {
            dot.classList.add('inactive');
            text.textContent = 'Transcription: Stopped';
            window.transcriptionIsRunning = false;
          }
        } else {
          // Fallback
          dot.classList.add('inactive');
          text.textContent = 'Transcription: Stopped';
          window.transcriptionIsRunning = false;
        }

        // Keep the empty-state wording in sync with the running state
        updateEmptyStateMessage();
      }

      // Legacy function for compatibility
      function updateStatus(isActive) {
        updateServerStatus(isActive);
      }

      // Update the live-translation status badge from translation_update payloads
      function updateTranslationStatus(data) {
        const dot = document.getElementById('translation-status-dot');
        const text = document.getElementById('translation-status-text');
        if (!dot || !text) return;
        dot.classList.remove('active', 'starting', 'inactive', 'error');
        const enabled = !!(data && data.enabled);
        const loaded = !!(data && data.model_loaded);
        const loading = !!(data && data.model_loading);
        const running = !!(data && data.is_running);
        if (!enabled) {
          dot.classList.add('inactive');
          text.textContent = 'Translation: Disabled';
        } else if (!running) {
          dot.classList.add('inactive');
          text.textContent = 'Translation: Stopped';
        } else if (loading || !loaded) {
          dot.classList.add('starting');
          text.textContent = 'Translation: Loading...';
        } else {
          dot.classList.add('active');
          text.textContent = 'Translation: Running';
        }
      }

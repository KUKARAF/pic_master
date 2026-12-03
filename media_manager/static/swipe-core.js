// Generic Tinder-style card-stack engine, shared by every swipe-based suggestion
// stream (faces, sets, categories, tags). Kept in its own file rather than app.js
// so this feature never has to touch the same lines app.js's other concurrent
// work does. Feature-specific bits (ranking, endpoints, card copy) are supplied
// per page via the `config` object passed to initSwipeStack — this file only
// knows about stack positioning, drag/keyboard gestures, and buffer bookkeeping.
//
// Decide gesture: up = confirm, down = reject ("no match", persisted via
// config.onReject and biases future suggestions away from it), left = skip
// ("not sure" — never persisted, never biases anything, just moves on).
// Cards peek horizontally (stacked left-to-right, full width) purely for the
// visual "stack of photos" look — that's unrelated to the decide gesture
// (dominant drag axis picks confirm/reject vs skip, not the peek direction).
// Ctrl/Cmd+Z undoes the last decision (reverses config.onUndo's persisted
// effect, if any, and puts the card back on top). Right arrow shows the
// current card's full photo full-screen; any further key (or a click) closes
// it, without also triggering whatever that key would otherwise have done.

// Shared across every stack instance on a page (e.g. search.html can have both
// a tag stack and a person stack) — one overlay, not one per stack.
let _fullviewOverlay = null;
let _fullviewOpen = false;

function _getFullviewOverlay() {
  if (_fullviewOverlay) return _fullviewOverlay;
  const overlay = document.createElement('div');
  overlay.className = 'swipe-fullview-overlay';
  // .swipe-fullview-frame is display:inline-block, so it shrinks to exactly
  // the <img>'s own rendered box (the img has no explicit width/height, just
  // max-width/max-height — so there's no object-fit letterboxing gap to
  // account for) — the highlight box can then just be plain CSS percentages
  // of that frame, no pixel math needed, and it stays correctly positioned
  // through any resize for free.
  const frame = document.createElement('div');
  frame.className = 'swipe-fullview-frame';
  const img = document.createElement('img');
  const highlight = document.createElement('div');
  highlight.className = 'swipe-fullview-highlight';
  frame.appendChild(img);
  frame.appendChild(highlight);
  overlay.appendChild(frame);
  overlay.addEventListener('click', _hideFullview);
  document.body.appendChild(overlay);
  _fullviewOverlay = overlay;
  return overlay;
}

function _showFullview(src, bbox) {
  const overlay = _getFullviewOverlay();
  overlay.querySelector('img').src = src;
  const highlight = overlay.querySelector('.swipe-fullview-highlight');
  // bbox is [x1,y1,x2,y2] normalized 0..1 — from the YOLO stream's live
  // detections (_next_tag_suggestions_by_model) or a stored region/detection
  // box attached to embedding-ranked tag cards (_attach_tag_bbox). Absent for
  // other suggestion streams, which just show the plain photo as before.
  if (Array.isArray(bbox) && bbox.length === 4) {
    const [x1, y1, x2, y2] = bbox;
    highlight.style.left = (x1 * 100) + '%';
    highlight.style.top = (y1 * 100) + '%';
    highlight.style.width = ((x2 - x1) * 100) + '%';
    highlight.style.height = ((y2 - y1) * 100) + '%';
    highlight.style.display = 'block';
  } else {
    highlight.style.display = 'none';
  }
  overlay.classList.add('open');
  _fullviewOpen = true;
}

function _hideFullview() {
  if (_fullviewOverlay) _fullviewOverlay.classList.remove('open');
  _fullviewOpen = false;
}

// Registered once at module load, before any per-stack keydown listener below
// (each initSwipeStack() call adds its own listener later, and same-element
// document listeners run in registration order) — so this always sees a
// fullview-dismissing keypress first and can suppress it before the
// corresponding stack tries to also treat that key as a decide/undo action.
document.addEventListener('keydown', (e) => {
  if (!_fullviewOpen) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  _hideFullview();
});

function _isEditableTarget(target) {
  return !!target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable);
}

window.initSwipeStack = function (config) {
  // How many not-yet-decided candidates the stack tries to keep buffered
  // ahead of you — every swipe tops it back up via fetchMoreUrl. Defaults to
  // 10 (today's behavior everywhere) unless a page passes its own
  // config.bufferSize (find_person.html's "keep searching until X are found"
  // slider, via the returned handle's setBufferSize). `let`, not `const`, so
  // that slider can adjust it without tearing down/re-creating the stack.
  let BUFFER_SIZE = config.bufferSize || 10;
  const DECIDE_THRESHOLD = 90; // px vertical drag distance that commits a decision
  // Cards fill the (viewport-sized) stack box, so cards behind the top one peek out
  // BELOW it: each step down is translated PEEK_Y px and scaled by PEEK_SCALE
  // (transform-origin bottom centre, see .swipe-card). Nothing moves sideways, so
  // nothing can overflow the screen. style.css reserves 28px under the card for
  // MAX_PEEK * PEEK_Y.
  const PEEK_Y = 12;
  const PEEK_SCALE = 0.04;
  const MAX_VISIBLE = 3;

  const stackEl = document.getElementById(config.stackElId);
  const confirmBtn = document.getElementById(config.confirmBtnId);
  const rejectBtn = document.getElementById(config.rejectBtnId);
  if (!stackEl) return;

  let queue = (config.initialCards || []).slice(0, BUFFER_SIZE);
  const known = new Set(queue.map(c => c.ref)); // queued or already-decided refs
  let fetching = false;
  // Error from the most recent refill when it failed (null after a success). With an
  // empty queue it replaces the empty state with an error + Retry; with cards on screen
  // those stay and the failure is only reported (toast) — the next refill retries.
  let loadError = null;
  // Every one of these streams is an embedding-vs-whole-library (or
  // similar) scan server-side — real CPU cost, not a cheap lookup. Firing it
  // the instant the page loads meant just opening a couple of tabs could
  // stack up several of these concurrently and starve everything else on the
  // single-process GIL. `started` gates that first fetch behind an explicit
  // click (see renderEmptyState's "not started yet" branch below) — true
  // immediately only if the page pre-seeded real cards via initialCards
  // (matches today's behavior for any page that does that), or if the page
  // itself already gated construction behind its own explicit user action
  // (config.autoStart: true — e.g. search.html's own "Start review"/"Review
  // with YOLO"/"Review with SigLIP 2" buttons, which only call initSwipeStack at
  // all once one of them is clicked, so there's no need to also show this
  // engine's OWN internal Start button afterward).
  let started = queue.length > 0 || !!config.autoStart;
  // When false, this stack ignores keyboard + drag decisions — used so a paused
  // stack (e.g. the main review while a calibration stack is on top) doesn't also
  // react to arrow keys (every instance registers its own document keydown listener).
  let active = true;
  let dragging = null; // {ref, startX, startY, dx, dy, el}
  const history = []; // [{card, action}, ...] — most recent decision last

  function visibleCount() {
    return Math.max(1, Math.min(MAX_VISIBLE, BUFFER_SIZE, queue.length));
  }

  function cardEl(card, index) {
    const el = document.createElement('div');
    el.className = 'swipe-card';
    el.dataset.ref = card.ref;
    el.style.zIndex = String(BUFFER_SIZE - index);
    // Top card keeps a clean (empty) transform so drag math starts from identity.
    if (index > 0) el.style.transform = `translateY(${index * PEEK_Y}px) scale(${1 - index * PEEK_SCALE})`;

    const { imageUrl, questionHtml, scoreText, metaHtml, originalUrl } = config.renderCard(card);
    // draggable="false": a native link/image drag swallows the mouseup, which
    // left `dragging` stuck so the NEXT click anywhere (e.g. a set in a modal
    // on top of the stack) committed a swipe on whatever card was on top.
    const imgTag = `<img src="${imageUrl}" alt="suggestion" draggable="false">`;
    el.innerHTML = `
      ${originalUrl
        ? `<a class="swipe-card-img-link" href="${originalUrl}" target="_blank" rel="noopener" draggable="false">${imgTag}</a>`
        : imgTag}
      <div class="swipe-card-body">
        <div class="swipe-card-question">${questionHtml}</div>
        <div class="swipe-card-score">${scoreText}</div>
        ${metaHtml ? `<div class="swipe-card-meta">${metaHtml}</div>` : ''}
      </div>
      <div class="swipe-card-stamp stamp-yes">SAME</div>
      <div class="swipe-card-stamp stamp-no">NOT</div>
      <div class="swipe-card-stamp stamp-skip">NOT SURE</div>
    `;
    if (index === 0) bindTopCardGestures(el, card);
    return el;
  }

  function renderEmptyState() {
    // Checked before `fetching`/config.emptyStateHtml — a page's own "genuinely
    // nothing found" UI (e.g. find_person.html's threshold-expand panel) must
    // only ever appear after a real search has run, never before one's even
    // been started.
    if (!started) {
      stackEl.innerHTML = '<button type="button" class="btn-similar swipe-start-btn">▶ Start reviewing</button>';
      const startBtn = stackEl.querySelector('.swipe-start-btn');
      startBtn.addEventListener('click', function () {
        started = true;
        maybeFetchMore();
        render();
      });
      return;
    }
    // `fetching` (not "is this the very first load") is what actually
    // distinguishes "still waiting on results" from "genuinely nothing left" —
    // it's true for the initial buffer-fill exactly the same as any later
    // refill, so one flag covers both without a separate first-load tracker.
    // Relies on maybeFetchMore() having already been kicked off (and its
    // synchronous fetching=true already set) before this ever runs — see the
    // call-order note at the bottom of initSwipeStack.
    if (fetching) {
      stackEl.innerHTML = '<div class="swipe-empty swipe-searching">SEARCHING<span class="dot">.</span><span class="dot">.</span><span class="dot">.</span></div>';
      return;
    }
    // A failed load is not "nothing left": show the error + Retry instead.
    if (loadError) {
      window.swipeShowLoadError(stackEl, loadError, retryLoad);
      return;
    }
    if (typeof config.emptyStateHtml === 'function') {
      config.emptyStateHtml(stackEl);
    } else {
      stackEl.innerHTML = config.emptyStateHtml || '<div class="swipe-empty">This is not the photo you are looking for.</div>';
    }
  }

  function render() {
    stackEl.innerHTML = '';
    if (queue.length === 0) {
      renderEmptyState();
      if (typeof config.onTopCardChange === 'function') config.onTopCardChange(null);
      return;
    }
    const visible = queue.slice(0, visibleCount());
    // Append back-to-front so the first (top) card ends up last in DOM order / on top visually.
    for (let i = visible.length - 1; i >= 0; i--) {
      stackEl.appendChild(cardEl(visible[i], i));
    }
    maybeFetchMore();
    // Fires on every render, not just genuine top-card changes (e.g. a
    // refill that doesn't move the current card to a new one still calls
    // this again) — cheap and idempotent for consumers (find_person.html's
    // auto-approve timer just cancels+rearms), so no need to track "did the
    // ref actually change" here.
    if (typeof config.onTopCardChange === 'function') config.onTopCardChange(topCard());
  }

  function topCard() {
    return queue[0] || null;
  }

  // `known` grows forever over a long session (every card ever seen, decided
  // or not) and must always be sent to the server in full: the ranking is
  // recomputed from scratch every refill, so any already-seen card left out
  // of the exclude list can resurface at the top of the ranked candidates.
  // The client would then silently re-discard it as already-known (see the
  // loop below), adding zero new cards — the buffer looks permanently stuck
  // even though the server is "succeeding". This previously happened for
  // real: `known` was sent as a GET query string, which both has a hard size
  // limit (fails around 64KB / ~15000 refs) and was, for a while, truncated
  // client-side to stay under it — the truncation itself caused exactly this
  // stuck-buffer symptom well before the URL length limit ever came into
  // play. Sending it as a POST body removes both problems at once.
  async function maybeFetchMore(biasKey, biasAction) {
    // Gated centrally here (not just in the Start button's click handler) so
    // nothing — setBufferSize's slider, the returned handle's refill(), a
    // future caller — can accidentally kick off the heavy scan before the
    // user has actually clicked Start.
    if (!started || fetching || queue.length >= BUFFER_SIZE) return;
    fetching = true;
    let fetchedCards = [];
    let failed = null;
    try {
      const need = BUFFER_SIZE - queue.length;
      const url = config.fetchMoreUrl(known, biasKey, biasAction, need);
      if (url) {
        const data = await window.swipeFetchJson(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ exclude: Array.from(known) }),
        });
        fetchedCards = data.cards || [];
      }
    } catch (e) {
      // Not "no suggestions": surfaced below, and the next refill (any render/decide
      // that finds the buffer short) tries again.
      failed = e;
    } finally {
      loadError = failed;
      if (failed) window.swipeReportLoadError(failed);   // once per failed request
      fetching = false;
      // Checked here, success or failure, fresh at resolution time (not "is
      // this the stack's very first fetch ever"): decide()'s
      // setTimeout(render, 180) can fire before a slower refill resolves
      // (ranking scans the whole library, easily >180ms), showing the real
      // empty state while this fetch is still in flight. If that already
      // happened, the queue is sitting at 0 right now even though this isn't
      // the stack's first load, and nothing else will ever repaint to reveal
      // what this fetch found (or confirm there's genuinely nothing left)
      // unless it does so itself.
      const wasEmpty = queue.length === 0;
      for (const card of fetchedCards) {
        if (known.has(card.ref)) continue;
        known.add(card.ref);
        queue.push(card);
      }
      if (wasEmpty) {
        render();
      }
    }
  }

  // Retry button on the load-error state: start the fetch first so the repaint shows
  // SEARCHING… rather than the error again (same call-order rule as reset()).
  function retryLoad() {
    loadError = null;
    maybeFetchMore();
    render();
  }

  function sendRequest(req) {
    if (!req) return;
    fetch(req.url, {
      method: req.method || 'POST',
      headers: req.body ? { 'Content-Type': 'application/json' } : undefined,
      body: req.body ? JSON.stringify(req.body) : undefined,
    }).catch(() => {});
  }

  async function decide(action) {
    const card = topCard();
    if (!card) return;
    const el = stackEl.querySelector(`.swipe-card[data-ref="${CSS.escape(card.ref)}"]`);
    if (el) flyOut(el, action);
    queue.shift();
    history.push({ card, action });

    // 'skip' ("not sure") never persists anything and never biases future
    // suggestions — it's purely "don't show me this one again this session"
    // (already covered by `known`, which every queued card is added to
    // regardless of how it's eventually decided).
    if (action !== 'skip') {
      sendRequest(action === 'confirm'
        ? (config.onConfirm ? config.onConfirm(card) : null)
        : (config.onReject ? config.onReject(card) : null));
      const biasKey = config.biasKeyFor ? config.biasKeyFor(card) : card.ref;
      maybeFetchMore(biasKey, action);
    } else {
      maybeFetchMore();
    }
    setTimeout(render, el ? 180 : 0);
  }

  function undo() {
    if (!history.length) return;
    const { card, action } = history.pop();
    if (action !== 'skip' && config.onUndo) {
      sendRequest(config.onUndo(card, action));
    }
    queue.unshift(card);
    render();
  }

  function flyOut(el, action) {
    el.classList.add('dragging');
    let dx = 0, dy = 0, rot = 0;
    if (action === 'confirm') { dy = -700; rot = -6; }
    else if (action === 'reject') { dy = 700; rot = 6; }
    else { dx = -700; rot = -12; } // skip
    el.style.transition = 'transform .25s ease, opacity .25s ease';
    el.style.transform = `translate(${dx}px, ${dy}px) rotate(${rot}deg)`;
    el.style.opacity = '0';
  }

  function bindTopCardGestures(el, card) {
    const stampYes = el.querySelector('.stamp-yes');
    const stampNo = el.querySelector('.stamp-no');
    const stampSkip = el.querySelector('.stamp-skip');

    function resetStamps() {
      stampYes.style.opacity = '0';
      stampNo.style.opacity = '0';
      stampSkip.style.opacity = '0';
    }

    function pointerDown(e) {
      if (!active) return;
      if (!e.touches && e.button !== 0) return;
      // Also blocks the browser's own drag/text-selection gesture (see cardEl);
      // the click that opens the original still fires.
      if (!e.touches) e.preventDefault();
      const point = e.touches ? e.touches[0] : e;
      dragging = { ref: card.ref, startX: point.clientX, startY: point.clientY, dx: 0, dy: 0, el };
      el.classList.add('dragging');
      window.addEventListener('mousemove', pointerMove);
      window.addEventListener('touchmove', pointerMove, { passive: false });
      window.addEventListener('mouseup', pointerUp);
      window.addEventListener('touchend', pointerUp);
      window.addEventListener('blur', cancelDrag);
      window.addEventListener('contextmenu', cancelDrag);
      // Capture phase: this press has already passed window's capture, so only
      // a LATER press fires it — proof the release was lost, so drop the drag.
      window.addEventListener('mousedown', cancelDrag, true);
    }

    function detach() {
      window.removeEventListener('mousemove', pointerMove);
      window.removeEventListener('touchmove', pointerMove);
      window.removeEventListener('mouseup', pointerUp);
      window.removeEventListener('touchend', pointerUp);
      window.removeEventListener('blur', cancelDrag);
      window.removeEventListener('contextmenu', cancelDrag);
      window.removeEventListener('mousedown', cancelDrag, true);
    }

    // Snap the card back without deciding anything.
    function cancelDrag() {
      detach();
      dragging = null;
      el.classList.remove('dragging');
      el.style.transform = '';
      resetStamps();
    }

    function pointerMove(e) {
      if (!dragging) return;
      // A drag only exists while the button pressed ON the card is still held.
      // If the release was lost (released outside the window, alt-tab, …), the
      // first move with no button down drops the drag, so a later click
      // elsewhere can never fling the card.
      if (!e.touches && (e.buttons & 1) === 0) { cancelDrag(); return; }
      e.preventDefault && e.preventDefault();
      const point = e.touches ? e.touches[0] : e;
      dragging.dx = point.clientX - dragging.startX;
      dragging.dy = point.clientY - dragging.startY;
      const rot = dragging.dy / 18;
      el.style.transform = `translate(${dragging.dx}px, ${dragging.dy}px) rotate(${rot}deg)`;
      stampYes.style.opacity = String(Math.max(0, Math.min(1, -dragging.dy / DECIDE_THRESHOLD)));
      stampNo.style.opacity = String(Math.max(0, Math.min(1, dragging.dy / DECIDE_THRESHOLD)));
      stampSkip.style.opacity = String(Math.max(0, Math.min(1, -dragging.dx / DECIDE_THRESHOLD)));
    }

    function pointerUp(e) {
      if (!dragging) { detach(); return; }
      // Only the left button's release ends a drag (a right-click mid-drag
      // already cancelled it via contextmenu).
      if (!e.touches && e.type === 'mouseup' && e.button !== 0) return;
      const { dx, dy, ref } = dragging;
      // Never decide a card other than the one the drag started on (e.g. the
      // keyboard already decided it mid-drag), nor while the stack is paused.
      const top = topCard();
      if (!active || !top || top.ref !== ref) { cancelDrag(); return; }
      detach();
      dragging = null;
      // Left is a distinct third action (skip/"not sure"); right is
      // deliberately not bound to anything yet. Dominant axis picks between
      // vertical (confirm/reject) and leftward (skip) when the drag is diagonal.
      const leftDominant = dx < 0 && Math.abs(dx) >= Math.abs(dy);
      const magnitude = leftDominant ? Math.abs(dx) : Math.abs(dy);
      if (magnitude < DECIDE_THRESHOLD) {
        el.classList.remove('dragging');
        el.style.transform = '';
        resetStamps();
        return;
      }
      if (leftDominant) {
        decide('skip');
      } else {
        decide(dy < 0 ? 'confirm' : 'reject');
      }
    }

    el.addEventListener('mousedown', pointerDown);
    el.addEventListener('touchstart', pointerDown, { passive: true });
  }

  if (confirmBtn) confirmBtn.addEventListener('click', () => decide('confirm'));
  if (rejectBtn) rejectBtn.addEventListener('click', () => decide('reject'));

  document.addEventListener('keydown', (e) => {
    if (!active) return;
    if (_isEditableTarget(e.target)) return;

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      undo();
      return;
    }

    const card = topCard();
    if (!card) return;
    if (e.key === 'ArrowUp') {
      e.preventDefault();
      decide('confirm');
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      decide('reject');
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      decide('skip');
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      const fileId = card.file_id != null ? card.file_id : card.id;
      _showFullview('/image/' + fileId, card.bbox);
    } else if (config.extraKeys && !e.ctrlKey && !e.metaKey && !e.altKey) {
      // Page-specific single-key actions that are none of confirm/reject/skip
      // — they act on the top card but persist something this engine knows
      // nothing about, so the page issues the request itself and then drives
      // the stack through the returned handle (location_detail.html's "s" =
      // "this photo's whole SET belongs at this location", one keystroke
      // instead of accepting every photo of the shoot one by one).
      // Deliberately the last branch of this chain, so no built-in key can
      // ever be shadowed by a page's map, and gated by the exact same guards
      // above: an inactive (paused) stack, a keypress inside an input /
      // textarea / contenteditable, or no top card all skip it, and an open
      // fullview overlay never reaches here at all (the module-level listener
      // registered before this one stops propagation to dismiss itself).
      // Modifier-held combos are left to the browser (Ctrl/⌘+S must still be
      // "save page", not an adopt).
      const extra = config.extraKeys[e.key.toLowerCase()];
      if (typeof extra === 'function') {
        e.preventDefault();
        extra(card);
      }
    }
  });

  // A stack that starts empty (every page today passes initialCards: []) no
  // longer auto-fetches here on its own — renderEmptyState's `!started`
  // branch shows a "Start reviewing" button instead, and the click handles
  // kicking off maybeFetchMore() itself. See the `started` flag's comment
  // above for why. The one exception is config.autoStart (already `started`
  // by the time we get here) — that means the PAGE already gated getting
  // this far behind its own button, so the fetch needs kicking off right
  // now instead of waiting for a click on a button this engine never shows.
  if (config.autoStart) maybeFetchMore();
  render();

  // getTopCard/decide let a page-specific script drive the stack externally
  // (e.g. set_detail.html's "add to a different set" flow, which needs to
  // inspect the current card and then trigger the same reject path a manual
  // down-swipe takes) without duplicating any queue/history/re-render logic.
  // setBufferSize backs find_person.html's "keep searching until X are
  // found" slider — raising the target immediately kicks off a refill (the
  // existing maybeFetchMore already only fetches while queue.length is below
  // BUFFER_SIZE, so a lower target just lets the buffer drain down to it
  // naturally rather than discarding already-fetched cards).
  return {
    refill: () => maybeFetchMore(),
    getTopCard: () => topCard(),
    decide: (action) => decide(action),
    setBufferSize: (n) => { BUFFER_SIZE = Math.max(1, n); maybeFetchMore(); },
    // pause()/resume() gate this stack's keyboard + drag decisions without tearing it
    // down, so a second stack (e.g. calibration) can take over input while this one
    // stays rendered underneath. reset() empties the queue/seen/history and refetches
    // from scratch — used to reopen a reused calibration stack cleanly.
    pause: () => { active = false; },
    resume: () => { active = true; },
    isActive: () => active,
    // Replace the queue with an explicit set of cards and re-render — lets a caller
    // drive the stack in discrete batches (e.g. calibration feeding one bisect round
    // at a time) instead of via fetchMoreUrl.
    load: (cards) => {
      queue = (cards || []).slice();
      known.clear();
      queue.forEach((c) => known.add(c.ref));
      history.length = 0;
      started = true;
      render();
    },
    // reset() is load()'s "start over from the server" sibling: same clearing, but the
    // refetch is kicked off BEFORE the re-render so `fetching` is already true and the
    // user sees SEARCHING… instead of a flash of the page's "nothing found" empty state
    // (see the call-order note in renderEmptyState). Used when a filter that lives in
    // fetchMoreUrl changes — find_person.html's "hide faces that match someone else
    // better" toggle would otherwise not visibly do anything until the buffer drained.
    reset: () => {
      queue = [];
      known.clear();
      history.length = 0;
      started = true;
      maybeFetchMore();
      render();
    },
    // Discard buffered cards a bulk action just answered on the server's behalf.
    // location_detail's "S" places a photo's whole SET at a location: its siblings
    // are settled the instant that request returns, but they are already sitting in
    // this queue and would otherwise still be asked about one by one. Unlike reset()
    // this keeps `history`, so Ctrl+Z on the action that triggered it still works,
    // and keeps `known`, so a refill doesn't immediately re-deal them either.
    drop: (predicate) => {
      const before = queue.length;
      queue = queue.filter((card) => !predicate(card));
      const removed = before - queue.length;
      if (removed) render();
      return removed;
    },
  };
};

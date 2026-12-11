(function () {
  'use strict';

  var GL = window.GameLogic;
  var PALETTE = GL.COLOR_PALETTE;

  var FLIGHT_MS = 220;
  var WAVE_PAUSE_MS = 90;
  var POP_MS = 260;

  // ---------- Theme ----------
  // One persisted choice resolves to a semantic token set in style.css.
  // `system` follows OS light/dark changes live; legacy light/dark values
  // from the old two-theme toggle are migrated without surprising users.
  var THEME_STORAGE_KEY = 'colourwars-theme';
  var themeToggleBtn = document.getElementById('theme-toggle-btn');
  var themeColorMeta = document.getElementById('theme-color-meta');
  var THEME_OPTIONS = [
    { id: 'system', label: 'System', note: 'Follows this device', preview: ['#10141d', '#8292ff', '#f1f0eb'] },
    { id: 'classic', label: 'Classic', note: 'Balanced and focused', preview: ['#10141d', '#202838', '#8292ff'] },
    { id: 'night', label: 'Night', note: 'Low-light contrast', preview: ['#06080d', '#161c28', '#70a6ff'] },
    { id: 'paper', label: 'Paper', note: 'Bright and crisp', preview: ['#f1f0eb', '#ffffff', '#4053c7'] },
    { id: 'neon', label: 'Neon', note: 'Arcade energy', preview: ['#09051a', '#20133b', '#46e5ff'] },
    { id: 'mono', label: 'Mono', note: 'Quiet and minimal', preview: ['#181818', '#292929', '#e4e4df'] }
  ];
  var THEME_META_COLORS = {
    classic: '#10141d', night: '#06080d', paper: '#f1f0eb', neon: '#09051a', mono: '#181818'
  };

  function getStoredTheme() {
    try {
      var stored = localStorage.getItem(THEME_STORAGE_KEY);
      if (stored === 'dark') return 'night';
      if (stored === 'light') return 'paper';
      return THEME_OPTIONS.some(function (t) { return t.id === stored; }) ? stored : 'system';
    } catch (e) { return 'system'; }
  }
  function setStoredTheme(theme) {
    try { localStorage.setItem(THEME_STORAGE_KEY, theme); } catch (e) { /* private mode etc. - just won't persist */ }
  }
  function systemPrefersLight() {
    return !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches);
  }
  function resolveTheme(choice) {
    return choice === 'system' ? (systemPrefersLight() ? 'paper' : 'classic') : choice;
  }
  function applyTheme(choice) {
    var resolved = resolveTheme(choice);
    document.documentElement.setAttribute('data-theme-choice', choice);
    document.documentElement.setAttribute('data-theme', resolved);
    if (themeColorMeta) themeColorMeta.setAttribute('content', THEME_META_COLORS[resolved]);
    if (themeToggleBtn) {
      var selectedTheme = THEME_OPTIONS.filter(function (t) { return t.id === choice; })[0];
      themeToggleBtn.textContent = 'Theme · ' + selectedTheme.label;
      themeToggleBtn.setAttribute('aria-label', 'Change theme. Current theme: ' + selectedTheme.label);
    }
  }

  applyTheme(getStoredTheme());

  if (themeToggleBtn) {
    themeToggleBtn.addEventListener('click', function () {
      var current = document.documentElement.getAttribute('data-theme-choice') || 'system';
      var index = THEME_OPTIONS.findIndex(function (t) { return t.id === current; });
      var next = THEME_OPTIONS[(index + 1) % THEME_OPTIONS.length];
      applyTheme(next.id);
      setStoredTheme(next.id);
      showToast(next.label + ' theme');
    });
  }

  if (window.matchMedia) {
    var colourSchemeQuery = window.matchMedia('(prefers-color-scheme: light)');
    var followSystemTheme = function () {
      if (document.documentElement.getAttribute('data-theme-choice') === 'system') applyTheme('system');
    };
    if (colourSchemeQuery.addEventListener) colourSchemeQuery.addEventListener('change', followSystemTheme);
    else if (colourSchemeQuery.addListener) colourSchemeQuery.addListener(followSystemTheme);
  }

  // ---------- AI opponent ----------
  // Each seat is independently Human or AI (setup.players[i].isAI, toggled
  // per-player in the setup screen) - any mix works, from all-human to a
  // single human among AI opponents to a fully AI-vs-AI game. MCTS
  // simulations/move is a plain tradeoff between move strength and "AI is
  // thinking" wait time - tune here if needed.
  var AI_SIMULATIONS = 30;
  var THINKING_YIELD_MS = 50; // lets the "AI is thinking" indicator paint before the blocking search runs
  var AI_INSIGHT_DISPLAY_MS = 900; // readable without making every AI turn feel artificially paused
  var AI_INSIGHT_TOP_N = 3; // how many candidate moves get a badge on the board
  // Plies (total, not per seat) at the start of a live game for which an AI
  // seat samples its move in proportion to visit counts instead of taking
  // the most-visited one - matching selfplay.py's temperature_moves=10, the
  // same quantity for the same reason. Without it, MCTS play is fully
  // deterministic, so two identical bots replay a bit-identical game every
  // single time and a human who loses a game can replay the AI's whole side
  // of it move for move. The cost is real and accepted: inside these plies
  // the AI can draw a move the search only glanced at, so it plays slightly
  // below its own strength during the opening. Set to 0 to disable.
  var AI_OPENING_TEMPERATURE_PLIES = 10;
  var aiThinkingEl = document.getElementById('ai-thinking');
  var aiInsightEl = document.getElementById('ai-insight');

  function isAiTurn() {
    return state && state.players[state.currentPlayerIndex].isAI;
  }

  // ---------- DOM refs ----------
  var setupScreen = document.getElementById('setup-screen');
  var gameScreen = document.getElementById('game-screen');
  var winScreen = document.getElementById('win-screen');
  var historyScreen = document.getElementById('history-screen');
  var rulesScreen = document.getElementById('rules-screen');
  var homeScreen = document.getElementById('home-screen');
  var botsScreen = document.getElementById('bots-screen');
  var engineScreen = document.getElementById('engine-screen');
  var settingsScreen = document.getElementById('settings-screen');

  // The single place every screen transition goes through - every call site
  // used to hand-toggle .hidden on whichever two screens it cared about,
  // duplicated per transition. winScreen is an overlay drawn ON TOP of the
  // game screen, not one of the swappable screens here, so it isn't in this
  // map - showScreen() always hides it (every real transition should start
  // from a clean, non-overlaid view); showWinScreen() is the only thing
  // that ever reveals it, when a game actually just ended.
  var screensByName = {
    setup: setupScreen,
    game: gameScreen,
    history: historyScreen,
    rules: rulesScreen,
    home: homeScreen,
    bots: botsScreen,
    engine: engineScreen,
    settings: settingsScreen
  };

  // DOM-only: swaps which screen is visible, touches nothing else. Kept
  // separate from showScreen() below so the hashchange listener can apply a
  // route without writing location.hash right back (which would just cause
  // a redundant, harmless-but-wasteful second hashchange).
  function applyScreen(name) {
    Object.keys(screensByName).forEach(function (key) {
      // Guarded: older browser-test fixtures are static copies of markup
      // from before history/rules screens existed, so they don't have every
      // element this map lists - same reason every other optional element
      // in this file (aiInsightToggleEl, reviewGameBtn, etc.) is guarded.
      if (screensByName[key]) screensByName[key].classList.toggle('hidden', key !== name);
    });
    if (winScreen) winScreen.classList.add('hidden');
    renderNav(); // keeps the active nav-item highlight and Share/Export's enabled state current on every transition
  }

  // Every screen has a public route name distinct from its internal key -
  // "play"/"games" rather than "setup"/"history" - because those are the
  // names that will actually show up in the address bar and get shared.
  // "game" (the board) has no nav item of its own - you only ever reach it
  // by way of Play's start button, a replayed/shared position, or (later)
  // Puzzle/Analysis - so it gets a neutral route rather than one implying a
  // specific way of getting there. Deliberately NOT here: puzzle/analysis
  // mode. Those are launcher actions that land on the "game" screen with
  // different chrome, not screens of their own - giving them their own
  // route would mean tracking the same "what are we showing" state in two
  // places (the hash AND the inPuzzleMode-style flag), which is exactly the
  // drift this whole rework is meant to rule out.
  var ROUTE_FOR_SCREEN = {
    setup: 'play', game: 'game', history: 'games', rules: 'rules',
    home: 'home', bots: 'bots', engine: 'about', settings: 'settings'
  };
  var SCREEN_FOR_ROUTE = {
    play: 'setup', game: 'game', games: 'history', rules: 'rules',
    home: 'home', bots: 'bots', about: 'engine', engine: 'engine', settings: 'settings'
  };

  // The single place every screen transition goes through - every call site
  // used to hand-toggle .hidden on whichever two screens it cared about,
  // duplicated per transition; now they all call this, so the address bar
  // can never drift from what's actually on screen. winScreen is an overlay
  // drawn ON TOP of the game screen, not one of the swappable screens here,
  // so it isn't in screensByName/ROUTE_FOR_SCREEN - applyScreen() always
  // hides it (every real transition should start from a clean, non-overlaid
  // view); showWinScreen() is the only thing that ever reveals it, when a
  // game actually just ended.
  // name === 'game' is exempt from the guard here because the only direct
  // showScreen('game') callers left after loadGameFromReplay/openPuzzle/
  // openAnalysis added their own early confirmLeaveGameIfNeeded() (see
  // those functions) are ones re-displaying the SAME already-live position
  // (Home's "Continue game" button; those three passing alreadyConfirmed
  // themselves once they've already asked). showScreen() has no way to
  // tell "same game" from "about to be replaced" by the name alone, which
  // is exactly why those three ask before they touch `state`, not here.
  function showScreen(name, alreadyConfirmed) {
    if (name !== 'game' && !alreadyConfirmed && !confirmLeaveGameIfNeeded()) return false;
    applyScreen(name);
    var route = ROUTE_FOR_SCREEN[name];
    if (route && location.hash !== '#/' + route) location.hash = '#/' + route;
    return true;
  }

  // Browser back/forward (or a bookmarked/typed hash) already moves
  // location.hash before this event fires - unlike a click, there's no
  // "don't change the hash" option. Declining means pushing the hash back
  // to match what's still actually on screen, which itself fires another
  // hashchange; suppressHashChange skips that corrective one rather than
  // re-running (and re-prompting) this same check against it.
  var suppressHashChange = false;
  window.addEventListener('hashchange', function () {
    if (suppressHashChange) { suppressHashChange = false; return; }
    var route = location.hash.replace(/^#\/?/, '');
    var name = SCREEN_FOR_ROUTE[route];
    // An unrecognized/empty route (including one that names a screen that
    // doesn't exist YET, e.g. a future #/bots typed in by hand) leaves
    // whatever's currently showing alone rather than forcing a change -
    // there's nothing sensible to fall back to that isn't just guessing.
    if (!name) return;
    if (name !== 'game' && !confirmLeaveGameIfNeeded()) {
      var currentRoute = ROUTE_FOR_SCREEN[currentScreenName()];
      if (currentRoute && location.hash !== '#/' + currentRoute) {
        suppressHashChange = true;
        location.hash = '#/' + currentRoute;
      }
      return;
    }
    // Only ever reached mid-session (this listener can't fire before the
    // page has loaded once), so 'game' is always safe here - unlike the
    // one-time initial-load bootstrap below, `state` already holds
    // whatever game was in progress before the user navigated away from it.
    if (name === 'history') renderHistoryScreen(); // don't show stale data on a back/forward return to Games
    else if (name === 'bots') renderBotsScreen();
    else if (name === 'engine') { /* About is static. */ }
    else if (name === 'settings') renderSettingsScreen();
    else if (name === 'home') renderHome();
    applyScreen(name);
  });

  // ---------- Navigation (drawer / sidebar) ----------
  // ONE list, rendered into the ONE #nav-list element that exists in the
  // DOM - it's presented as a slide-out drawer on mobile or a persistent
  // sidebar on desktop purely via CSS (see style.css's 860px breakpoint),
  // never as two separately-maintained element trees, so there is no way
  // for the two presentations to disagree about what's in the list.
  //
  // `action` is a real function reference (not a screen name routed through
  // a generic showScreen() call) so each item can reuse whatever its
  // existing open*() function already does beyond a bare screen swap -
  // openHistory() re-renders the list first, backToSetup() resets
  // animation/puzzle state, etc. `built: false` items have no action at
  // all and render disabled - none left as of the Bots/Engine/Settings
  // build, but the flag stays so a future item can land the same way.
  var NAV_ITEMS = [
    { id: 'play', label: 'Play', built: true, action: function () { return backToSetup(); } },
    { id: 'bots', label: 'Bots', built: true, action: function () { return openBots(); } },
    { id: 'rules', label: 'Rules', built: true, action: function () { return openRules(); } },
    { id: 'games', label: 'Games', built: true, action: function () { return openHistory(); } },
    { id: 'puzzle', label: 'Puzzle', built: true, action: function () { return openPuzzle(); } },
    { id: 'analysis', label: 'Analysis', built: true, action: function () { return openAnalysis(); } },
    { id: 'settings', label: 'Settings', built: true, action: function () { return openSettings(); } },
    { id: 'about', label: 'About', built: true, action: function () { return openEngine(); } }
  ];

  function currentScreenName() {
    for (var key in screensByName) {
      if (screensByName[key] && !screensByName[key].classList.contains('hidden')) return key;
    }
    return null;
  }

  // Which item (if any) reads as "you are here". Per-id rather than a
  // generic screen-match for every item, because "puzzle" doesn't have a
  // screen of its own to match against - it's a mode flag on top of
  // 'game' - and forcing one abstraction to cover both cases would just
  // recreate the two-sources-of-truth problem this rework exists to avoid.
  function isNavItemActive(item) {
    var current = currentScreenName();
    if (item.id === 'play') return current === 'setup';
    if (item.id === 'games') return current === 'history';
    if (item.id === 'rules') return current === 'rules';
    if (item.id === 'bots') return current === 'bots';
    if (item.id === 'about') return current === 'engine';
    if (item.id === 'settings') return current === 'settings';
    if (item.id === 'puzzle') return inPuzzleMode === true;
    if (item.id === 'analysis') return inAnalysisMode === true;
    return false;
  }

  // True while there's a real, unfinished position on the board (a live
  // game OR an in-progress puzzle) AND the board is what's actually
  // showing - navigating to Rules/Games/etc from anywhere else can't lose
  // anything, since the board isn't what's currently in view.
  function isGameInProgress() {
    return !!state && !state.gameOver && !!gameScreen && !gameScreen.classList.contains('hidden');
  }

  // The single confirm() call for "you're about to lose a live game" -
  // showScreen() below is where most callers get this for free, but a
  // handful (loadGameFromReplay, openPuzzle, openAnalysis) overwrite
  // `state` themselves before they'd ever reach showScreen('game') - by
  // then the guard would be too late, the overwrite already done. Those
  // call this explicitly, first, before touching anything.
  function confirmLeaveGameIfNeeded() {
    return !isGameInProgress() || window.confirm('You have a game in progress - leave it?');
  }

  function activateNavItem(item) {
    if (!item.built) return;
    var proceeded = item.action();
    // Only an explicit `false` (a guard actually declined) leaves the
    // drawer open, so the user can back out of the confirm without also
    // losing their place in the menu - any other falsy return (nothing to
    // do, e.g. no puzzle today) closes it same as before this existed.
    if (proceeded !== false) closeDrawer(); // no-op when not open (desktop, or already closed)
  }

  var navListEl = document.getElementById('nav-list');

  function renderNav() {
    if (navListEl) {
      navListEl.innerHTML = '';
      NAV_ITEMS.forEach(function (item) {
        if (item.id === 'puzzle' && puzzles.length === 0) return; // hidden entirely, not just disabled
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'nav-item';
        if (!item.built) {
          btn.className += ' nav-item-disabled';
          btn.disabled = true;
          btn.textContent = item.label;
          var soon = document.createElement('span');
          soon.className = 'nav-item-soon';
          soon.textContent = 'Soon';
          btn.appendChild(soon);
        } else {
          btn.textContent = item.label;
          if (isNavItemActive(item)) {
            btn.className += ' active';
            btn.setAttribute('aria-current', 'page');
          }
          btn.addEventListener('click', function () { activateNavItem(item); });
        }
        navListEl.appendChild(btn);
      });
    }
    // In-game actions: real, pre-existing buttons (not re-created here) -
    // just kept enabled/disabled to match whether there's anything to
    // share/export right now. Both already no-op safely if clicked with no
    // state (see shareCurrentPosition/exportCurrentGame), so this is a
    // usability nicety, not a correctness requirement.
    if (shareBtn) shareBtn.disabled = !state;
    if (shareAnalysisBtn) shareAnalysisBtn.disabled = !state;
    if (exportGameBtn) exportGameBtn.disabled = !state || !gameStartCwn;
  }

  // ---------- Drawer (mobile) / sidebar (desktop) chrome ----------
  var navPanelEl = document.getElementById('nav-panel');
  var navScrimEl = document.getElementById('nav-scrim');
  var hamburgerBtn = document.getElementById('hamburger-btn');
  var sidebarCollapseBtn = document.getElementById('sidebar-collapse-btn');
  var topbarLogoLink = document.getElementById('topbar-logo-link');
  var navLogoLink = document.getElementById('nav-logo-link');
  var isDrawerOpen = false;
  var drawerSwipeStartX = null;
  var drawerSwipeStartY = null;

  function isMobileNavMode() {
    return !!(window.matchMedia && window.matchMedia('(max-width: 859px)').matches);
  }

  function trapDrawerFocus(e) {
    if (!navPanelEl) return;
    var focusable = navPanelEl.querySelectorAll('button:not([disabled]), a[href]');
    if (focusable.length === 0) return;
    var first = focusable[0];
    var last = focusable[focusable.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  }

  function onDrawerKeydown(e) {
    if (e.key === 'Escape') { closeDrawer(); return; }
    if (e.key === 'Tab') trapDrawerFocus(e);
  }

  function openDrawer() {
    if (!navPanelEl || isDrawerOpen || !isMobileNavMode()) return;
    isDrawerOpen = true;
    navPanelEl.classList.add('open');
    navPanelEl.setAttribute('role', 'dialog');
    navPanelEl.setAttribute('aria-modal', 'true');
    if (navScrimEl) navScrimEl.classList.remove('hidden');
    document.body.classList.add('nav-open');
    if (hamburgerBtn) hamburgerBtn.setAttribute('aria-expanded', 'true');
    navPanelEl.focus();
    document.addEventListener('keydown', onDrawerKeydown);
  }

  function closeDrawer() {
    if (!isDrawerOpen) return;
    isDrawerOpen = false;
    if (navPanelEl) {
      navPanelEl.classList.remove('open');
      navPanelEl.removeAttribute('role');
      navPanelEl.removeAttribute('aria-modal');
    }
    if (navScrimEl) navScrimEl.classList.add('hidden');
    document.body.classList.remove('nav-open');
    document.removeEventListener('keydown', onDrawerKeydown);
    if (hamburgerBtn) {
      hamburgerBtn.setAttribute('aria-expanded', 'false');
      hamburgerBtn.focus();
    }
  }

  if (hamburgerBtn) {
    hamburgerBtn.addEventListener('click', function () {
      if (isDrawerOpen) closeDrawer(); else openDrawer();
    });
  }
  if (navScrimEl) navScrimEl.addEventListener('click', closeDrawer);

  // Swipe-left-to-close - a plain, single-touch horizontal gesture check,
  // not a full gesture library: mostly-horizontal, mostly-leftward, past a
  // small threshold so an incidental brush doesn't close it.
  if (navPanelEl) {
    navPanelEl.addEventListener('touchstart', function (e) {
      if (e.touches.length !== 1) return;
      drawerSwipeStartX = e.touches[0].clientX;
      drawerSwipeStartY = e.touches[0].clientY;
    }, { passive: true });
    navPanelEl.addEventListener('touchend', function (e) {
      if (drawerSwipeStartX === null) return;
      var touch = e.changedTouches[0];
      var dx = touch.clientX - drawerSwipeStartX;
      var dy = touch.clientY - drawerSwipeStartY;
      drawerSwipeStartX = null;
      drawerSwipeStartY = null;
      if (dx < -50 && Math.abs(dx) > Math.abs(dy) * 1.5) closeDrawer();
    }, { passive: true });
  }

  // The logo goes to Home, not Play - see the Home section further down for
  // what that screen actually shows. Whichever logo is actually visible
  // (topbar on mobile, sidebar on desktop) navigates the same way;
  // href="#/home" is there as a plain-HTML fallback (e.g. no-JS, or a
  // right-click "open in new tab") and the click handler still runs the
  // real confirm-gated navigation on top of it (openHome isn't defined yet
  // at this point in the file, but this function reference isn't CALLED
  // until a real click happens, long after the whole script has run).
  function goHome(e) {
    e.preventDefault();
    activateNavItem({ id: 'home', built: true, action: function () { return openHome(); } });
  }
  if (topbarLogoLink) topbarLogoLink.addEventListener('click', goHome);
  if (navLogoLink) navLogoLink.addEventListener('click', goHome);

  // Desktop sidebar collapse - persisted alongside the theme preference
  // (see THEME_STORAGE_KEY above) so it survives a reload the same way.
  var SIDEBAR_COLLAPSED_KEY = 'colourwars-sidebar-collapsed';
  function getStoredSidebarCollapsed() {
    try { return localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === 'true'; } catch (e) { return false; }
  }
  function setStoredSidebarCollapsed(collapsed) {
    try { localStorage.setItem(SIDEBAR_COLLAPSED_KEY, collapsed ? 'true' : 'false'); } catch (e) { /* private mode etc. */ }
  }
  function applySidebarCollapsed(collapsed) {
    if (navPanelEl) navPanelEl.classList.toggle('collapsed', collapsed);
    if (sidebarCollapseBtn) sidebarCollapseBtn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
  }
  applySidebarCollapsed(getStoredSidebarCollapsed());
  if (sidebarCollapseBtn) {
    sidebarCollapseBtn.addEventListener('click', function () {
      var collapsed = !navPanelEl.classList.contains('collapsed');
      applySidebarCollapsed(collapsed);
      setStoredSidebarCollapsed(collapsed);
    });
  }

  var aiInsightToggleEl = document.getElementById('ai-insight-toggle');
  var aiInsightToggleInputEl = document.getElementById('ai-insight-toggle-input');

  // Checked by default (matches the feature's original always-on behaviour);
  // unchecking skips the search-summary display, the pause that
  // exists purely so there's time to read it (so turning this off also
  // makes AI turns noticeably faster), AND the "AI is thinking..." spinner
  // itself - there was no separate control for that, and it's the same
  // "insight into what the AI is doing" surface, so one checkbox covers both.
  function showAiInsight() {
    return !!(aiInsightToggleInputEl && aiInsightToggleInputEl.checked);
  }

  var policyHeatmapToggleInputEl = document.getElementById('policy-heatmap-toggle-input');
  function showPolicyHeatmap() {
    return !!(policyHeatmapToggleInputEl && policyHeatmapToggleInputEl.checked);
  }
  if (policyHeatmapToggleInputEl) {
    policyHeatmapToggleInputEl.addEventListener('change', renderAnalysis);
  }

  var evalBarEl = document.getElementById('eval-bar');
  var evalBarFillEl = document.getElementById('eval-bar-fill');
  var evalBarLabelEl = document.getElementById('eval-bar-label');
  var evalLeftPlayerEl = document.getElementById('eval-left-player');
  var evalRightPlayerEl = document.getElementById('eval-right-player');

  var playerCountButtonsEl = document.getElementById('player-count-buttons');
  var playerListEl = document.getElementById('player-list');
  var startGameBtn = document.getElementById('start-game-btn');
  var modelLoadErrorEl = document.getElementById('model-load-error');

  var turnLabelEl = document.getElementById('turn-label');
  var turnDotEl = document.getElementById('turn-dot');
  var turnHelpEl = document.getElementById('turn-help');
  var playersStripEl = document.getElementById('players-strip');
  var statsPanelEl = document.getElementById('stats-panel');
  var boardEl = document.getElementById('board');
  var fxLayerEl = document.getElementById('fx-layer');
  var boardWrapEl = document.querySelector('.board-wrap');
  var shareBtn = document.getElementById('share-btn');
  var shareAnalysisBtn = document.getElementById('share-analysis-btn');
  var exportGameBtn = document.getElementById('export-game-btn');
  var importGameBtn = document.getElementById('import-game-btn');
  var toastEl = document.getElementById('toast');
  var toastTimer = null;

  function showToast(message) {
    if (!toastEl) return;
    clearTimeout(toastTimer);
    toastEl.textContent = message;
    toastEl.classList.remove('hidden');
    toastTimer = setTimeout(function () { toastEl.classList.add('hidden'); }, 2400);
  }

  var winDotEl = document.getElementById('win-dot');
  var winTitleEl = document.getElementById('win-title');
  var playAgainBtn = document.getElementById('play-again-btn');

  var backFromHistoryBtn = document.getElementById('back-from-history-btn');
  var clearHistoryBtn = document.getElementById('clear-history-btn');
  var historyListEl = document.getElementById('history-list');
  var historyStatsPanelEl = document.getElementById('history-stats-panel');

  var backFromRulesBtn = document.getElementById('back-from-rules-btn');

  var puzzleFeedbackEl = document.getElementById('puzzle-feedback');

  var moveHistoryListEl = document.getElementById('move-history-list');

  // ---------- Setup state ----------
  var setup = {
    numPlayers: 2,
    players: [
      // aiVersionIteration: null means "whatever the default/latest build
      // ships" - the zero-fetch, zero-latency path. Set only when a player's
      // row has its AI version dropdown explicitly changed (see
      // renderPlayerList) - each AI seat can be a different checkpoint.
      { name: 'Player 1', color: PALETTE[0].hex, isAI: false, aiVersionIteration: null },
      { name: 'Player 2', color: PALETTE[1].hex, isAI: false, aiVersionIteration: null },
      { name: 'Player 3', color: PALETTE[2].hex, isAI: false, aiVersionIteration: null },
      { name: 'Player 4', color: PALETTE[3].hex, isAI: false, aiVersionIteration: null }
    ]
  };

  // ---------- AI version picker (per seat) ----------
  // The browser AI defaults to whatever python -m colourwars.export_weights
  // last shipped as js/ai/weights.js (window.AI_WEIGHTS / window.AI_VERSION,
  // loaded eagerly via <script> so the default is ready with zero extra
  // latency). js/ai/versions/index.json separately lists every PROMOTED
  // iteration (python -m colourwars.export_all_versions) - picking one
  // fetches its weights on demand instead of bundling every past version
  // into the page's default load. Each AI seat picks independently (see
  // renderPlayerList's per-row <select>), so two AI opponents in the same
  // game can be different checkpoints - the cache/info maps below are keyed
  // by iteration precisely so the same version picked for two different
  // seats (or the default one, already loaded) is never fetched twice.
  var defaultIteration = window.AI_VERSION ? window.AI_VERSION.iteration : null;
  var versionWeightsCache = {}; // iteration(number) -> weights object
  var versionInfoByIteration = {}; // iteration(number) -> {iteration, elo, winRateVsRandom, measuredOnFixedHarness, promoted}
  var availableVersions = []; // [{iteration, file, elo, winRateVsRandom, measuredOnFixedHarness}, ...] from index.json, newest first
  var versionsLoadFailed = false;

  if (defaultIteration != null) {
    versionWeightsCache[defaultIteration] = window.AI_WEIGHTS;
    versionInfoByIteration[defaultIteration] = window.AI_VERSION;
  }

  fetch('js/ai/versions/index.json')
    .then(function (res) { return res.ok ? res.json() : []; })
    .then(function (versions) {
      availableVersions = versions.slice().sort(function (a, b) { return b.iteration - a.iteration; });
      availableVersions.forEach(function (v) {
        if (!(v.iteration in versionInfoByIteration)) {
          versionInfoByIteration[v.iteration] = {
            iteration: v.iteration, generationLabel: v.generationLabel, elo: v.elo,
            winRateVsRandom: v.winRateVsRandom, measuredOnFixedHarness: v.measuredOnFixedHarness,
            preReset: v.preReset, promoted: true
          };
        }
      });
      refreshAllPlayerVersionSelects();
      // index.json resolves asynchronously - if the visitor already opened
      // one of these screens before it landed, refresh it now instead of
      // leaving it stuck on its "loading" placeholder.
      var shown = currentScreenName();
      if (shown === 'bots') renderBotsScreen();
      else if (shown === 'engine') { /* About is static. */ }
      else if (shown === 'home') renderHome();
    })
    .catch(function () {
      // No network / fetch blocked (e.g. some browsers restrict fetch() for
      // file:// pages) - the default AI_WEIGHTS still works fine, there's
      // just nothing else to pick from.
      versionsLoadFailed = true;
      if (currentScreenName() === 'bots') renderBotsScreen();
    });

  // Resolves to weights.js's shape ({policyLogits-net weight tree}) for
  // `iteration`, fetching once and caching forever after - repeat calls for
  // an iteration already loaded (including the eagerly-bundled default)
  // resolve immediately with no network round-trip.
  function ensureVersionWeightsLoaded(iteration) {
    if (versionWeightsCache[iteration]) return Promise.resolve(versionWeightsCache[iteration]);
    var entry = availableVersions.filter(function (v) { return v.iteration === iteration; })[0];
    if (!entry) return Promise.reject(new Error('unknown AI version: iteration ' + iteration));
    return fetch('js/ai/versions/' + entry.file)
      .then(function (res) {
        if (!res.ok) throw new Error('fetch failed: ' + res.status);
        return res.json();
      })
      .then(function (weights) {
        versionWeightsCache[iteration] = weights;
        return weights;
      });
  }

  function anyAiSeatsInPlay() {
    return setup.players.slice(0, setup.numPlayers).some(function (p) { return p.isAI; });
  }

  // G-series models use their generation name publicly; legacy models keep
  // their iteration identity. The numeric schedule value remains the cache
  // key, preserving old saved games and the existing I36 selection.
  function versionPublicLabel(v) {
    return v && v.generationLabel ? v.generationLabel : ('I' + v.iteration);
  }

  function updateAiInsightToggleVisibility() {
    var show = anyAiSeatsInPlay();
    if (aiInsightToggleEl) aiInsightToggleEl.classList.toggle('hidden', !show);
  }

  // Options for one player's version <select>: "Latest" (the eagerly-loaded
  // default, value="") first, then every other promoted iteration newest
  // first. Skips a duplicate entry if the default happens to also appear in
  // availableVersions (it always will, once index.json loads).
  // ---------- Bot ladder (T8) ----------
  // Same underlying data as before (one promoted checkpoint per entry) -
  // presented as opponents with a name/avatar/rating instead of raw build
  // artefacts ("iteration 29"). Every promoted iteration is playable
  // immediately - the tier name/avatar is flavour, not a gate (there used
  // to be a progressive-unlock requirement here; removed on request, so any
  // two iterations - including two bots against each other, no human seat
  // required - can be picked directly). Ranked oldest (weakest) to newest
  // (strongest) among whatever's actually been promoted, excluding the
  // current default build (see buildVersionOptions - "Latest" is a
  // separate, always-available dev-default entry, not part of the ladder).
  // Falls back to "Tier N" for any rank beyond the named list, so this
  // never breaks as more iterations get promoted.
  var BOT_LADDER = [
    { name: 'Rookie', avatar: '🌱' },
    { name: 'Challenger', avatar: '⚔️' },
    { name: 'Veteran', avatar: '🛡️' },
    { name: 'Champion', avatar: '👑' },
    { name: 'Grandmaster', avatar: '🏆' },
    { name: 'Legend', avatar: '⭐' }
  ];

  function botTierForRank(rank) {
    return BOT_LADDER[rank] || { name: 'Tier ' + (rank + 1), avatar: '🤖' };
  }

  // Ladder-eligible versions (excludes the default), oldest first = rank 0.
  function ladderVersionsAscending() {
    return availableVersions
      .filter(function (v) { return v.iteration !== defaultIteration; })
      .slice()
      .sort(function (a, b) { return a.iteration - b.iteration; });
  }

  function buildVersionOptions() {
    var opts = [];
    if (defaultIteration != null) {
      var defInfo = versionInfoByIteration[defaultIteration] || { iteration: defaultIteration };
      opts.push({ value: '', label: 'Production · ' + versionPublicLabel(defInfo) + ' · Recommended' });
    }
    var ladder = ladderVersionsAscending();
    ladder.forEach(function (v, rank) {
      var tier = botTierForRank(rank);
      var difficulty = Math.max(1, Math.round(((rank + 1) / Math.max(ladder.length, 1)) * 5));
      var label = versionPublicLabel(v) + ' · ' + tier.avatar + ' ' + tier.name + ' · Difficulty ' + difficulty + '/5';
      opts.push({ value: String(v.iteration), label: label });
    });
    return opts;
  }

  // Re-populates every already-rendered row's version <select> in place
  // (not a full renderPlayerList() re-render, which would rebuild the name
  // <input> elements too and drop whatever a player is mid-typing) - used
  // when index.json finishes loading after the setup screen is already on
  // screen, so a row rendered before that still gets the full version list.
  function refreshAllPlayerVersionSelects() {
    var rows = playerListEl.querySelectorAll('.player-row');
    for (var i = 0; i < rows.length && i < setup.numPlayers; i++) {
      var sel = rows[i].querySelector('.player-ai-version-select');
      if (!sel) continue;
      var p = setup.players[i];
      sel.innerHTML = '';
      buildVersionOptions().forEach(function (o) {
        var opt = document.createElement('option');
        opt.value = o.value;
        opt.textContent = o.label;
        sel.appendChild(opt);
      });
      // Falls back to the default if the previously-picked iteration isn't
      // in the freshly-built list at all (e.g. index.json hadn't loaded yet
      // when this row was first rendered).
      var wanted = (p.aiVersionIteration == null) ? '' : String(p.aiVersionIteration);
      var wantedOption = Array.prototype.filter.call(sel.options, function (o) { return o.value === wanted; })[0];
      sel.value = wantedOption ? wanted : '';
    }
  }

  // ---------- Bots screen ----------
  var botRosterEl = document.getElementById('bot-roster');
  var backFromBotsBtn = document.getElementById('back-from-bots-btn');

  function allPlayableVersionsAscending() {
    var versions = availableVersions.slice();
    if (defaultIteration != null && !versions.some(function (v) { return v.iteration === defaultIteration; })) {
      versions.push(versionInfoByIteration[defaultIteration] || { iteration: defaultIteration });
    }
    return versions.sort(function (a, b) { return a.iteration - b.iteration; });
  }

  // Read-only roster view of the same ladder data buildVersionOptions()
  // already computes for the setup screen's <select> - presented as cards
  // to browse rather than options to pick, since picking who to actually
  // play against still happens on Play. Every entry is playable immediately
  // (no unlock gating - see the Bot ladder comment above); each card just
  // shows your own win/loss record against that iteration, if any.
  // B1: the per-screen render functions whose missing-element guard means
  // "this whole screen silently renders nothing", as opposed to the ~15
  // smaller per-button guards elsewhere in this file where a missing element
  // costs one control. Those stay quiet deliberately - a warning per
  // optional button would be noise, and a stale fixture missing one button
  // is not the failure worth catching. These three are: an empty Bots or
  // Settings screen looks like a loading bug, and the reason (a fixture or
  // cached index.html from before the element existed - see
  // regen_browser_fixtures.py) is invisible without being told.
  //
  // Scoped as four functions when agreed (2026-08-30); there are three.
  // The fourth, renderEngineScreen, does not exist and never did - the
  // About screen is static markup with no render step at all (see the
  // hashchange listener's `/* About is static. */`), so there is no guard
  // there to warn from.
  function warnMissingScreenElement(renderFunctionName, elementId) {
    console.warn('[Colour Wars] ' + renderFunctionName + '(): #' + elementId +
      ' is missing, so this screen will render empty. This usually means the page ' +
      'is a stale copy of index.html from before that element existed - regenerate ' +
      'browser test fixtures with python -m colourwars.tests.regen_browser_fixtures, ' +
      'or hard-reload a cached page.');
  }

  function renderBotsScreen() {
    if (!botRosterEl) { warnMissingScreenElement('renderBotsScreen', 'bot-roster'); return; }
    botRosterEl.innerHTML = '';
    if (availableVersions.length === 0 && !versionsLoadFailed) {
      var loading = document.createElement('div');
      loading.className = 'history-empty';
      loading.textContent = 'Loading opponents...';
      botRosterEl.appendChild(loading);
      return;
    }
    var ladder = allPlayableVersionsAscending();
    if (ladder.length === 0) {
      var empty = document.createElement('div');
      empty.className = 'history-empty';
      empty.textContent = 'Loading bot roster...';
      botRosterEl.appendChild(empty);
      return;
    }
    var stats = computeHistoryStats(loadGameHistory());
    ladder.forEach(function (v, rank) {
      var tier = botTierForRank(rank);
      var card = document.createElement('div');
      card.className = 'bot-card';

      var avatar = document.createElement('div');
      avatar.className = 'bot-card-avatar';
      avatar.textContent = tier.avatar;
      card.appendChild(avatar);

      var body = document.createElement('div');
      body.className = 'bot-card-body';

      var name = document.createElement('div');
      name.className = 'bot-card-name';
      name.textContent = v.generationLabel ? v.generationLabel : (v.iteration === defaultIteration ? 'Production' : tier.name);
      body.appendChild(name);

      if (v.iteration === defaultIteration) {
        var recommended = document.createElement('span');
        recommended.className = 'bot-card-recommended';
        recommended.textContent = 'Recommended';
        body.appendChild(recommended);
      }

      var meta = document.createElement('div');
      meta.className = 'bot-card-meta';
      var difficulty = Math.max(1, Math.round(((rank + 1) / ladder.length) * 5));
      meta.textContent = 'Difficulty ' + difficulty + ' of 5 · ' + versionPublicLabel(v);
      body.appendChild(meta);

      var description = document.createElement('div');
      description.className = 'bot-card-description';
      description.textContent = difficulty <= 1 ? 'A forgiving opponent for learning chain reactions.'
        : difficulty <= 2 ? 'Steady play with room to experiment.'
        : difficulty <= 3 ? 'A balanced tactical challenge.'
        : difficulty <= 4 ? 'Punishes loose positions and missed chains.'
        : 'The toughest available test of your board control.';
      body.appendChild(description);

      var record = stats.byBot[String(v.iteration)];
      if (record) {
        var recordLine = document.createElement('div');
        recordLine.className = 'bot-card-record';
        recordLine.textContent = 'Your record: ' + record.wins + '-' + (record.total - record.wins);
        body.appendChild(recordLine);
      }

      card.appendChild(body);

      var play = document.createElement('button');
      play.type = 'button';
      play.className = 'bot-card-play';
      play.textContent = 'Play';
      play.setAttribute('aria-label', 'Play against ' + name.textContent);
      play.addEventListener('click', (function (iteration) {
        return function () {
          setup.numPlayers = 2;
          setup.players[0].isAI = false;
          setup.players[1].isAI = true;
          setup.players[1].aiVersionIteration = iteration === defaultIteration ? null : iteration;
          renderPlayerCountButtons();
          renderPlayerList();
          showScreen('setup');
        };
      })(v.iteration));
      card.appendChild(play);
      botRosterEl.appendChild(card);
    });
  }

  function openBots() {
    renderBotsScreen();
    return showScreen('bots');
  }
  function closeBots() {
    showScreen('setup');
  }
  if (backFromBotsBtn) backFromBotsBtn.addEventListener('click', closeBots);

  // ---------- About screen ----------
  var backFromEngineBtn = document.getElementById('back-from-engine-btn');

  function openEngine() {
    return showScreen('engine');
  }
  function closeEngine() {
    showScreen('setup');
  }
  if (backFromEngineBtn) backFromEngineBtn.addEventListener('click', closeEngine);

  function renderPlayerCountButtons() {
    playerCountButtonsEl.innerHTML = '';
    [2, 3, 4].forEach(function (n) {
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = n;
      if (n === setup.numPlayers) btn.classList.add('active');
      btn.addEventListener('click', function () {
        setup.numPlayers = n;
        renderPlayerCountButtons();
        renderPlayerList();
      });
      playerCountButtonsEl.appendChild(btn);
    });
  }

  function swapColors(playerIndex, newColor) {
    var active = setup.players.slice(0, setup.numPlayers);
    var otherIndex = -1;
    active.forEach(function (p, i) {
      if (i !== playerIndex && p.color === newColor) otherIndex = i;
    });
    if (otherIndex !== -1) {
      var tmp = setup.players[otherIndex].color;
      setup.players[otherIndex].color = setup.players[playerIndex].color;
      setup.players[playerIndex].color = tmp;
    } else {
      setup.players[playerIndex].color = newColor;
    }
  }

  function renderPlayerList() {
    playerListEl.innerHTML = '';
    for (var i = 0; i < setup.numPlayers; i++) {
      (function (i) {
        var p = setup.players[i];
        var row = document.createElement('div');
        row.className = 'player-row';

        var input = document.createElement('input');
        input.type = 'text';
        input.maxLength = 16;
        input.value = p.name;
        input.setAttribute('aria-label', 'Player ' + (i + 1) + ' name');
        input.addEventListener('input', function () {
          p.name = input.value.trim() || ('Player ' + (i + 1));
        });
        row.appendChild(input);

        var swatches = document.createElement('div');
        swatches.className = 'swatches';
        PALETTE.forEach(function (c) {
          var sw = document.createElement('button');
          sw.type = 'button';
          sw.className = 'swatch';
          sw.style.setProperty('--swatch-color', c.hex);
          sw.setAttribute('aria-label', c.name);
          if (p.color === c.hex) sw.classList.add('selected');
          sw.addEventListener('click', function () {
            swapColors(i, c.hex);
            renderPlayerList();
          });
          swatches.appendChild(sw);
        });
        row.appendChild(swatches);

        var aiToggle = document.createElement('button');
        aiToggle.type = 'button';
        aiToggle.className = 'ai-toggle-btn';
        aiToggle.textContent = p.isAI ? 'AI' : 'Human';
        aiToggle.setAttribute('aria-label', 'Player ' + (i + 1) + ' is ' + (p.isAI ? 'AI' : 'Human') + ' - tap to toggle');
        if (p.isAI) aiToggle.classList.add('active');
        aiToggle.addEventListener('click', function () {
          p.isAI = !p.isAI;
          renderPlayerList();
        });
        row.appendChild(aiToggle);

        // Each AI seat picks its own opponent strength independently - this
        // is NOT a single "AI difficulty for the whole game" control, see
        // buildVersionOptions(). Only shown once this row is toggled to AI.
        if (p.isAI) {
          var verSelect = document.createElement('select');
          verSelect.className = 'player-ai-version-select';
          verSelect.setAttribute('aria-label', 'Player ' + (i + 1) + ' AI version');
          buildVersionOptions().forEach(function (o) {
            var opt = document.createElement('option');
            opt.value = o.value;
            opt.textContent = o.label;
            opt.disabled = o.disabled;
            if (!o.disabled && ((p.aiVersionIteration == null && o.value === '') ||
                (p.aiVersionIteration != null && o.value === String(p.aiVersionIteration)))) {
              opt.selected = true;
            }
            verSelect.appendChild(opt);
          });
          verSelect.addEventListener('change', function () {
            var val = verSelect.value;
            p.aiVersionIteration = (val === '') ? null : Number(val);
            // Pre-fetch as soon as it's picked rather than waiting for Start
            // Game, so the common case (picked well before starting) has the
            // weights ready with no extra wait once the game actually begins.
            if (p.aiVersionIteration != null) {
              ensureVersionWeightsLoaded(p.aiVersionIteration).catch(function (err) {
                console.error('Could not pre-fetch AI version ' + p.aiVersionIteration + ':', err);
              });
            }
          });
          row.appendChild(verSelect);
        }

        playerListEl.appendChild(row);
      })(i);
    }
    updateAiInsightToggleVisibility();
  }

  // ---------- Game state ----------
  var state = null;
  var animating = false;
  var cellEls = [];
  // Incremented whenever the current game is torn down (New Game / Start Game).
  // An animation captures the epoch it started in and aborts if it no longer
  // matches, so a cascade still in flight can never paint onto - or overwrite
  // the state of - a game that has since been replaced.
  var gameEpoch = 0;

  // ---------- Move history / position browsing ----------
  // boardHistory[0] is the empty starting board; boardHistory[i] is the
  // board immediately after moveList[i-1]. viewIndex is which snapshot is
  // currently displayed - equal to boardHistory.length-1 when "live" (the
  // normal case), or earlier while the player is browsing past positions
  // with the arrow keys or the move list, during which the board is
  // read-only and the live game keeps advancing untouched underneath.
  var boardHistory = [];
  // Parallel to boardHistory (same length, same push points) but keeps the
  // FULL GameState at each ply rather than just its board - a browsed
  // frame from boardHistory alone has no mover/hasMoved bookkeeping to
  // encode, so it can't be analysed. Only actually consumed by Analysis
  // mode (see computeQuickAnalysis/renderAnalysis) - normal play/puzzle
  // pay the (trivial - it's a reference, not a copy) cost of tracking it
  // too, rather than branching the bookkeeping itself by mode.
  var stateHistory = [];
  var moveList = [];
  var viewIndex = 0;
  // The CWN of whatever position this game actually began from - almost
  // always a fresh empty board, but a share-link load (see the ?cwn= check
  // near the bottom of this file) starts from wherever that link pointed
  // instead. Recorded once at game start so a full-game export (T6) always
  // has the real starting point, not an assumption that every game starts empty.
  var gameStartCwn = null;
  // Longest single-move cascade this game (most explosion waves triggered
  // by one placed dot) - tracked incrementally in commitMove, surfaced in
  // the finished-game record T7's history stores (see recordFinishedGame).
  var longestChainThisGame = 0;
  // Per-move {drop, label} from the most recent runGameReview() (T4), keyed
  // by index into moveList - null until a review has actually run, or after
  // any new game start/replay (a review is specific to one game's moves).
  var moveReviewData = null;

  function isViewingLive() {
    return viewIndex === boardHistory.length - 1;
  }

  // Standard board-game algebraic notation: files a-g left to right, ranks
  // 1-7 bottom to top - row 0 is rendered at the top of the DOM grid, so
  // rank counts down from rows as r increases.
  function toAlgebraic(r, c) {
    return String.fromCharCode(97 + c) + (state.rows - r);
  }

  // Inverse of toAlgebraic - used by game import to turn a stored move list
  // (algebraic notation, same as the move-history panel already shows) back
  // into board coordinates for replaying via GL.playMove.
  function fromAlgebraic(notation, rows) {
    var c = notation.charCodeAt(0) - 97;
    var rank = Number(notation.slice(1));
    return { row: rows - rank, col: c };
  }

  function buildBoardDom(rows, cols) {
    boardEl.innerHTML = '';
    cellEls = [];
    for (var r = 0; r < rows; r++) {
      var rowEls = [];
      for (var c = 0; c < cols; c++) {
        var cell = document.createElement('button');
        cell.type = 'button';
        cell.className = 'cell';
        cell.dataset.row = r;
        cell.dataset.col = c;

        // Coordinate labels: column letters along the bottom row, row
        // numbers along the left column, both in the cell's top-left corner
        // (the bottom-left cell carries both, e.g. "a1").
        var coordText = '';
        if (r === rows - 1) coordText += String.fromCharCode(97 + c);
        if (c === 0) coordText += String(rows - r);
        if (coordText) {
          var coord = document.createElement('span');
          coord.className = 'cell-coord';
          coord.textContent = coordText;
          cell.appendChild(coord);
        }

        var cluster = document.createElement('div');
        cluster.className = 'dot-cluster';
        cell.appendChild(cluster);
        cell.addEventListener('click', onCellClick);
        // r/c are `var`-declared loop counters shared by every iteration's
        // closures (function-scoped, not block-scoped) - by the time any of
        // these fire, they'd hold the loop's final post-exit value (rows,
        // cols) for every single cell, not the cell they're attached to.
        // Reading row/col from e.currentTarget.dataset at event time instead
        // (same fix onCellClick already uses) sidesteps that entirely.
        cell.addEventListener('mouseenter', function (e) {
          showChainPreview(Number(e.currentTarget.dataset.row), Number(e.currentTarget.dataset.col));
        });
        cell.addEventListener('mouseleave', clearChainPreview);
        cell.addEventListener('touchstart', function (e) {
          var row = Number(e.currentTarget.dataset.row);
          var col = Number(e.currentTarget.dataset.col);
          longPressFiredForTouch = false;
          clearTimeout(longPressTimer);
          longPressTimer = setTimeout(function () {
            longPressFiredForTouch = true;
            showChainPreview(row, col);
          }, LONG_PRESS_MS);
        }, { passive: true });
        cell.addEventListener('touchmove', cancelLongPress);
        cell.addEventListener('touchcancel', cancelLongPress);
        cell.addEventListener('touchend', function (e) {
          clearTimeout(longPressTimer);
          if (longPressFiredForTouch) {
            // A long-press already showed the preview - lifting the finger
            // should just dismiss it, not also commit the move via the
            // synthetic click browsers fire after touchend.
            e.preventDefault();
            clearChainPreview();
          }
        });
        boardEl.appendChild(cell);
        rowEls.push(cell);
      }
      cellEls.push(rowEls);
    }
  }

  function playerColor(playerId) {
    return state.players[playerId].color;
  }

  // ---------- Chain preview (hover on desktop, long-press on mobile) ----------
  // Highlights every cell a candidate move would detonate, cascading through
  // the full chain - a pure rules simulation via GL.applyMove (same function
  // commitMove uses for the real thing), never touching actual game state,
  // so hovering around costs nothing and can never desync the real board.
  var LONG_PRESS_MS = 380;
  var chainPreviewCells = [];
  var longPressTimer = null;
  var longPressFiredForTouch = false;

  function cancelLongPress() {
    clearTimeout(longPressTimer);
    if (longPressFiredForTouch) clearChainPreview();
    longPressFiredForTouch = false;
  }

  function clearChainPreview() {
    chainPreviewCells.forEach(function (el) {
      el.classList.remove('chain-preview-first', 'chain-preview-cascade');
      el.style.removeProperty('--chain-preview-color');
    });
    chainPreviewCells = [];
  }

  function showChainPreview(r, c) {
    if (animating || !state || state.gameOver || isAiTurn() || !isViewingLive()) return;
    var player = state.currentPlayerIndex;
    var hasMoved = state.players[player].hasMoved;
    if (!GL.isValidMove(state.board, r, c, player, hasMoved)) return;

    clearChainPreview();
    var dots = GL.placementDots(state, player);
    var result = GL.applyMove(state.board, r, c, player, state.rows, state.cols, dots);
    var color = playerColor(player);
    result.steps.forEach(function (step, waveIndex) {
      var cls = waveIndex === 0 ? 'chain-preview-first' : 'chain-preview-cascade';
      step.exploded.forEach(function (pos) {
        var el = cellEls[pos.row][pos.col];
        el.style.setProperty('--chain-preview-color', color);
        el.classList.add(cls);
        chainPreviewCells.push(el);
      });
    });
  }

  function renderCell(r, c, board) {
    var cellEl = cellEls[r][c];
    var data = board[r][c];
    var cluster = cellEl.querySelector('.dot-cluster');
    var coordinate = toAlgebraic(r, c);
    if (data.owner === null || data.count === 0) {
      cellEl.classList.remove('owned');
      cellEl.classList.remove('critical');
      cellEl.style.removeProperty('--cell-color');
      cluster.innerHTML = '';
      cluster.removeAttribute('data-count');
      cellEl.setAttribute('aria-label', coordinate + ', empty');
      return;
    }
    cellEl.classList.add('owned');
    cellEl.style.setProperty('--cell-color', playerColor(data.owner));
    // A cell can transiently hold more dots than its critical mass mid-cascade
    // (e.g. a corner whose two neighbours both explode on the same wave gains 2
    // at once). It always detonates on the very next wave, so mark it as unstable
    // rather than letting it read as a cell resting above its critical mass.
    if (data.count >= GL.getCriticalMass(r, c, state.rows, state.cols)) {
      cellEl.classList.add('critical');
    } else {
      cellEl.classList.remove('critical');
    }
    cluster.setAttribute('data-count', String(data.count));
    cluster.innerHTML = '';
    cellEl.setAttribute('aria-label', coordinate + ', ' + state.players[data.owner].name + ', ' + data.count + (data.count === 1 ? ' dot' : ' dots'));
    for (var i = 0; i < data.count; i++) {
      var dot = document.createElement('div');
      dot.className = 'dot';
      cluster.appendChild(dot);
    }
  }

  function renderBoard(board) {
    for (var r = 0; r < board.length; r++) {
      for (var c = 0; c < board[0].length; c++) {
        renderCell(r, c, board);
      }
    }
  }

  function renderTurnIndicator() {
    var p = state.players[state.currentPlayerIndex];
    turnLabelEl.textContent = p.name + "'s turn";
    turnDotEl.style.background = p.color;
    turnDotEl.style.color = p.color;
    if (turnHelpEl) {
      if (p.isAI) turnHelpEl.textContent = 'Board controls are paused while your opponent chooses a move.';
      else if (!p.hasMoved) turnHelpEl.textContent = 'Opening move: choose any empty square to place three dots.';
      else turnHelpEl.textContent = 'Choose one of your highlighted squares. Reach four dots to explode.';
    }
  }

  // ---------- Quick position analysis (no search) ----------
  // One deterministic NN.forward() call on a completed position, shared by
  // the move suggestion overlay and the position estimate. This is the raw
  // value head's bounded opinion, NOT a calibrated win probability. It uses
  // the bundled production evaluator and performs no MCTS, sampling, noise,
  // temperature, or async work. Deliberately always uses the
  // DEFAULT bundled network (window.AI_WEIGHTS), not whichever checkpoint an
  // AI opponent happens to be playing with (see the per-seat AI version
  // picker) - this is a neutral analysis engine available in every game,
  // including human-vs-human, the same way a chess site's eval bar isn't
  // tied to whatever bot you chose to play against. Full state snapshots
  // let history review show the estimate for the board actually on screen.
  function computeQuickAnalysis(targetState) {
    targetState = targetState || state;
    if (!targetState || targetState.gameOver) return null;
    var encoded = Encode.encodeState(targetState);
    var out = NeuralNet.forward(encoded, window.AI_WEIGHTS);
    var perm = Encode.relativeOwnerPerm(targetState);
    var absoluteValues = [];
    for (var pid = 0; pid < targetState.players.length; pid++) absoluteValues[pid] = out.value[perm[pid]];
    return {
      values: absoluteValues,
      policy: MCTS.maskedPolicy(targetState, out.policyLogits),
      state: targetState
    };
  }

  function clearPolicyHeatmap() {
    for (var r = 0; r < cellEls.length; r++) {
      for (var c = 0; c < cellEls[r].length; c++) {
        cellEls[r][c].classList.remove('heatmap-cell');
        cellEls[r][c].style.removeProperty('--heatmap-alpha');
      }
    }
  }

  // analysis is whatever computeQuickAnalysis() returned (or null) -
  // rendered here rather than recomputed, since renderAnalysis() below
  // already paid for the one forward pass this and renderEvalBar both need.
  function renderPolicyHeatmapFrom(analysis) {
    clearPolicyHeatmap();
    if (!showPolicyHeatmap() || !analysis) return;
    var cols = state.cols;
    // Normalized to THIS position's own strongest candidate, not a fixed
    // scale - a policy can be sharply peaked or fairly flat depending on the
    // position, and a fixed scale would make a flat-but-still-informative
    // position look like the network has no opinion at all.
    var maxProb = 0;
    for (var a = 0; a < analysis.policy.length; a++) {
      if (analysis.policy[a] > maxProb) maxProb = analysis.policy[a];
    }
    if (maxProb <= 0) return;
    for (a = 0; a < analysis.policy.length; a++) {
      if (analysis.policy[a] <= 0) continue;
      var r = Math.floor(a / cols), c = a % cols;
      var el = cellEls[r][c];
      el.classList.add('heatmap-cell');
      el.style.setProperty('--heatmap-alpha', String(analysis.policy[a] / maxProb));
    }
  }

  function renderEvalBarFrom(analysis) {
    if (!evalBarEl) return;
    if (!analysis || analysis.state.players.length !== 2) {
      evalBarEl.classList.add('hidden');
      evalBarEl.setAttribute('aria-hidden', 'true');
      return;
    }
    evalBarEl.classList.remove('hidden');
    evalBarEl.setAttribute('aria-hidden', 'false');
    var players = analysis.state.players;
    var gap = Math.max(-1, Math.min(1, (analysis.values[0] - analysis.values[1]) / 2));
    var magnitude = Math.abs(gap);
    var leader = gap > 0 ? 0 : 1;
    var label;
    if (magnitude < 0.10) label = 'Even position';
    else if (magnitude < 0.28) label = 'Slight edge — ' + players[leader].name;
    else if (magnitude < 0.55) label = 'Clear edge — ' + players[leader].name;
    else label = 'Strong edge — ' + players[leader].name;

    var markerPosition = 50 - gap * 42;
    var markerColor = magnitude < 0.10 ? 'var(--text-dim)' : players[leader].color;
    evalBarEl.style.setProperty('--eval-left-color', players[0].color);
    evalBarEl.style.setProperty('--eval-right-color', players[1].color);
    evalBarEl.style.setProperty('--eval-position', markerPosition + '%');
    evalBarEl.style.setProperty('--eval-marker-color', markerColor);
    evalBarEl.dataset.estimate = magnitude < 0.10 ? 'even' : (magnitude < 0.28 ? 'slight' : (magnitude < 0.55 ? 'clear' : 'strong'));
    evalBarLabelEl.textContent = label;
    evalLeftPlayerEl.textContent = players[0].name;
    evalRightPlayerEl.textContent = players[1].name;
    evalBarEl.setAttribute('aria-label', 'Position estimate: ' + label + '. Approximate model opinion, not a win probability.');
  }

  // Single entry point: computes the (possibly expensive-ish, though this
  // network is tiny) forward pass ONCE and feeds both T1 (eval bar) and T3
  // (policy heatmap) from it, rather than each recomputing independently.
  var quickAnalysisCache = [];

  // Evaluation is computed only after a complete logical move/cascade and
  // cached by history index. Browsing never displays the live board's value
  // beside an old board, and returning to a position never repeats inference.
  function renderAnalysis() {
    var targetState = stateHistory[viewIndex] || (isViewingLive() ? state : null);
    var canAnalyse = !!(targetState && !targetState.gameOver);
    var analysis = null;
    if (canAnalyse) {
      if (!quickAnalysisCache[viewIndex]) quickAnalysisCache[viewIndex] = computeQuickAnalysis(targetState);
      analysis = quickAnalysisCache[viewIndex];
    }
    renderEvalBarFrom(analysis);
    renderPolicyHeatmapFrom(analysis);
  }

  // ---------- Game review (T4) ----------
  // Fewer simulations than live play (AI_SIMULATIONS=60) - "a short search
  // at each position" per the brief, and a full game can be dozens of
  // positions, each evaluated once here (see runGameReview).
  var REVIEW_SIMULATIONS = 30;

  // Thresholds are changes in the normalized model score, from the mover's
  // own estimate just before their move to their own estimate just
  // after it (both from the same fixed default-network search, so every
  // move in a review is judged by the same referee regardless of which
  // checkpoint actually played it). They are deliberately broad, round
  // buckets rather than claims about objective move quality.
  var REVIEW_THRESHOLDS = [
    { max: 0.02, label: 'stable' },
    { max: 0.08, label: 'small-shift' },
    { max: 0.20, label: 'notable-shift' },
    { max: Infinity, label: 'major-shift' }
  ];

  function classifyDrop(drop) {
    for (var i = 0; i < REVIEW_THRESHOLDS.length; i++) {
      if (drop <= REVIEW_THRESHOLDS[i].max) return REVIEW_THRESHOLDS[i].label;
    }
    return 'major-shift';
  }

  // Full-game, absolute-player-id-indexed normalized model score from one search -
  // rootInsight() only gives the CURRENT mover's value; a move's "after"
  // evaluation needs the MOVER's value in a position where it's no longer
  // their turn, so this reads straight from the root node instead.
  function evaluateAllPlayers(evalState) {
    var root = MCTS.runMcts(evalState, window.AI_WEIGHTS, REVIEW_SIMULATIONS);
    var out = [];
    for (var k = 0; k < evalState.players.length; k++) {
      out.push((root.valueSum[k] / root.visitCount + 1) / 2);
    }
    return out;
  }

  var reviewGameBtn = document.getElementById('review-game-btn');
  var reviewProgressEl = null; // created on demand, see runGameReview

  // Replays the just-finished (or just-loaded) game from gameStartCwn move
  // by move - same replay mechanism as T6/T7 - evaluating each position
  // ONCE (N+1 evaluations for an N-move game, not 2N) and deriving each
  // move's model-score swing from two consecutive evaluations. Runs
  // asynchronously (one setTimeout-yielded position at a time) so a search
  // taking real wall-clock time per position doesn't freeze the page, and
  // shows progress since a full game can take a while at REVIEW_SIMULATIONS.
  function runGameReview() {
    if (!gameStartCwn || moveList.length === 0) return;
    var reviewMoveList = moveList.slice();
    var replayState = GL.decodeCwn(gameStartCwn);

    if (!reviewProgressEl) {
      reviewProgressEl = document.createElement('div');
      reviewProgressEl.className = 'review-progress';
      moveHistoryListEl.parentNode.insertBefore(reviewProgressEl, moveHistoryListEl);
    }
    reviewProgressEl.classList.remove('hidden');
    if (reviewGameBtn) reviewGameBtn.disabled = true;

    var results = [];
    var prevEval = evaluateAllPlayers(replayState);
    var i = 0;

    function step() {
      if (i >= reviewMoveList.length) {
        moveReviewData = results;
        reviewProgressEl.classList.add('hidden');
        if (reviewGameBtn) reviewGameBtn.disabled = false;
        renderMoveHistoryList();
        return;
      }
      reviewProgressEl.textContent = 'Analysing move ' + (i + 1) + ' of ' + reviewMoveList.length + '…';

      var mover = replayState.currentPlayerIndex;
      var coord = fromAlgebraic(reviewMoveList[i].notation, replayState.rows);
      var moveResult = GL.playMove(replayState, coord.row, coord.col);
      replayState = moveResult.state;

      var nextEval = replayState.gameOver
        ? (function () { var v = []; for (var k = 0; k < replayState.players.length; k++) v.push(k === replayState.winner ? 1 : 0); return v; })()
        : evaluateAllPlayers(replayState);

      var drop = Math.max(0, prevEval[mover] - nextEval[mover]);
      results.push({ drop: drop, label: classifyDrop(drop) });
      prevEval = nextEval;
      i++;
      setTimeout(step, 0); // yields to the browser between positions
    }

    setTimeout(step, 0);
  }

  function clearLegalMoveHighlights() {
    for (var r = 0; r < cellEls.length; r++) {
      for (var c = 0; c < cellEls[r].length; c++) {
        cellEls[r][c].classList.remove('legal-move');
        cellEls[r][c].setAttribute('aria-disabled', 'true');
      }
    }
  }

  // Highlights every cell the current player may legally click. Without
  // this, a player's second-and-later moves being restricted to their own
  // cells (see isValidMove) is invisible until they click somewhere that
  // silently does nothing - easy to mistake for the site being broken.
  function updateLegalMoveHighlights() {
    clearLegalMoveHighlights();
    if (!state || state.gameOver || isAiTurn() || !isViewingLive()) return;
    var player = state.currentPlayerIndex;
    var hasMoved = state.players[player].hasMoved;
    for (var r2 = 0; r2 < state.rows; r2++) {
      for (var c2 = 0; c2 < state.cols; c2++) {
        if (GL.isValidMove(state.board, r2, c2, player, hasMoved)) {
          cellEls[r2][c2].classList.add('legal-move');
          cellEls[r2][c2].setAttribute('aria-disabled', 'false');
        }
      }
    }
  }

  function renderPlayersStrip() {
    playersStripEl.innerHTML = '';
    state.players.forEach(function (p, i) {
      var chip = document.createElement('div');
      chip.className = 'player-chip';
      if (!p.active) chip.classList.add('eliminated');
      if (i === state.currentPlayerIndex && p.active) chip.classList.add('current');
      chip.style.setProperty('--chip-color', p.color);
      var dot = document.createElement('span');
      dot.className = 'dot';
      dot.style.background = p.color;
      chip.appendChild(dot);
      var label = document.createElement('span');
      label.textContent = p.name;
      chip.appendChild(label);
      // Per-seat, since each AI opponent can now be a different checkpoint
      // (see the per-row version <select> in renderPlayerList) - there's no
      // single "the AI version" to show once for the whole game any more.
      if (p.isAI && p.aiVersionInfo && p.aiVersionInfo.iteration != null) {
        var verLabel = document.createElement('span');
        verLabel.className = 'player-chip-ai-version';
        verLabel.textContent = versionPublicLabel(p.aiVersionInfo);
        chip.appendChild(verLabel);
      }
      playersStripEl.appendChild(chip);
    });
  }

  // Squares and dots controlled by each player, plus each figure as a
  // percentage of the WHOLE board's fixed capacity - not a share among
  // players - so early-game numbers correctly read as small (e.g. 2%) and
  // the percentages do NOT need to sum to 100% across players (most of the
  // board is typically still unclaimed). A cell can hold at most
  // criticalMass - 1 dots before it detonates, so the board's total dot
  // capacity is rows*cols*(criticalMass-1).
  function computeBoardStats(board) {
    board = board || state.board;
    var perPlayer = state.players.map(function () { return { cells: 0, dots: 0 }; });
    for (var r = 0; r < board.length; r++) {
      for (var c = 0; c < board[0].length; c++) {
        var cell = board[r][c];
        if (cell.owner !== null) {
          perPlayer[cell.owner].cells += 1;
          perPlayer[cell.owner].dots += cell.count;
        }
      }
    }
    var totalCells = state.rows * state.cols;
    var maxDotsPerCell = GL.getCriticalMass(0, 0, state.rows, state.cols) - 1;
    var totalDotCapacity = totalCells * maxDotsPerCell;
    return { perPlayer: perPlayer, totalCells: totalCells, totalDotCapacity: totalDotCapacity };
  }

  // One horizontal bar per metric (board share, dot share), split into one
  // colored segment per player sized to their percentage of `total` - a
  // stacked territory-control bar showing everyone's share at a glance,
  // rather than requiring a read-and-compare of the per-row percentages
  // below. A 0% player (never opened yet, or eliminated - elimination
  // means 0 cells, which means 0 dots too) contributes no segment at all
  // rather than a 0-width one.
  function buildShareBarGroup(label, players, getValue, total) {
    var group = document.createElement('div');
    group.className = 'share-bar-group';

    var lbl = document.createElement('div');
    lbl.className = 'share-bar-label';
    lbl.textContent = label;
    group.appendChild(lbl);

    var bar = document.createElement('div');
    bar.className = 'share-bar';
    players.forEach(function (p, i) {
      var v = getValue(i);
      if (v <= 0 || total <= 0) return;
      var pct = (v / total) * 100;
      var seg = document.createElement('div');
      seg.className = 'share-bar-segment';
      seg.style.background = p.color;
      seg.style.width = pct + '%';
      seg.title = p.name + ': ' + Math.round(pct) + '%';
      bar.appendChild(seg);
    });
    group.appendChild(bar);

    return group;
  }

  // board defaults to the live position; pass a boardHistory snapshot to
  // show the stats for whatever position is currently being browsed.
  function renderStatsPanel(board) {
    statsPanelEl.innerHTML = '';
    var boardStats = computeBoardStats(board);

    statsPanelEl.appendChild(buildShareBarGroup('Board share', state.players,
      function (i) { return boardStats.perPlayer[i].cells; }, boardStats.totalCells));
    statsPanelEl.appendChild(buildShareBarGroup('Dot share', state.players,
      function (i) { return boardStats.perPlayer[i].dots; }, boardStats.totalDotCapacity));

    state.players.forEach(function (p, i) {
      var s = boardStats.perPlayer[i];
      var cellPct = Math.round((s.cells / boardStats.totalCells) * 100);
      var dotPct = Math.round((s.dots / boardStats.totalDotCapacity) * 100);
      var avgPerSquare = s.cells > 0 ? (s.dots / s.cells) : null;

      var row = document.createElement('div');
      row.className = 'stat-row';
      if (!p.active) row.classList.add('eliminated');

      var dot = document.createElement('span');
      dot.className = 'stat-dot';
      dot.style.background = p.color;
      row.appendChild(dot);

      var name = document.createElement('span');
      name.className = 'stat-name';
      name.textContent = p.name;
      row.appendChild(name);

      var squares = document.createElement('span');
      squares.className = 'stat-value';
      squares.innerHTML = '<b>' + s.cells + '</b> sq (' + cellPct + '%)';
      row.appendChild(squares);

      var dots = document.createElement('span');
      dots.className = 'stat-value';
      dots.innerHTML = '<b>' + s.dots + '</b> dots (' + dotPct + '%)';
      row.appendChild(dots);

      var avg = document.createElement('span');
      avg.className = 'stat-value';
      avg.innerHTML = '<b>' + (avgPerSquare === null ? '-' : avgPerSquare.toFixed(1)) + '</b> avg';
      row.appendChild(avg);

      statsPanelEl.appendChild(row);
    });
  }

  // Chess-style move table: one row per round, one column per seat, e.g.
  // for a 2p game "1.  e4  c5" / "2.  Nf3  Nc6". Emits flat children
  // (ply-label, then one cell per seat) with no per-row wrapper - the CSS
  // grid's own row-wrapping lays them out, since grid-template-columns
  // below is exactly (numPlayers + 1) wide.
  //
  // Rows are NOT just moveList sliced into fixed numPlayers-sized chunks -
  // turn order skips an eliminated player (see gameLogic's elimination
  // handling), so once someone is out, a naive moveIdx % numPlayers column
  // assignment drifts: it keeps assuming every seat moves every round, so
  // the survivors' moves creep sideways into whichever column that math
  // lands on, rather than staying in their own player's column. Each move
  // instead carries its own real `seat` (state.currentPlayerIndex at the
  // moment it was made - see commitMove/replayGameFromExport), and a round
  // ends - a new row starts - whenever the next move's seat has already
  // been filled in the current row, i.e. turn order has wrapped back
  // around. An eliminated seat's column just stops getting filled from
  // then on; it doesn't get reused or reshuffled into a still-open column.
  function renderMoveHistoryList() {
    var numPlayers = state.players.length;
    moveHistoryListEl.style.gridTemplateColumns = 'auto repeat(' + numPlayers + ', 1fr)';
    moveHistoryListEl.innerHTML = '';

    var rows = [];
    var currentRow = null;
    var seenSeats = null;
    for (var moveIdx = 0; moveIdx < moveList.length; moveIdx++) {
      // seat is always recorded from iteration onward; the moveIdx %
      // numPlayers fallback only covers a move pushed by in-memory state
      // from just before this fix (e.g. a game already open across a live
      // deploy) and is itself subject to the same drift it's patching over.
      var mv = moveList[moveIdx];
      var seat = (typeof mv.seat === 'number') ? mv.seat : (moveIdx % numPlayers);
      if (!currentRow || seenSeats[seat]) {
        currentRow = [];
        for (var s = 0; s < numPlayers; s++) currentRow.push(null);
        seenSeats = {};
        rows.push(currentRow);
      }
      currentRow[seat] = moveIdx;
      seenSeats[seat] = true;
    }

    rows.forEach(function (row, roundIdx) {
      var ply = document.createElement('span');
      ply.className = 'move-ply';
      ply.textContent = (roundIdx + 1) + '.';
      moveHistoryListEl.appendChild(ply);

      for (var seat = 0; seat < numPlayers; seat++) {
        var cell = document.createElement('span');
        cell.className = 'move-cell';
        var idx = row[seat];
        if (idx !== null) {
          var m = moveList[idx];
          var boardIdx = idx + 1; // this move produced boardHistory[boardIdx]
          cell.appendChild(document.createTextNode(m.notation));
          cell.style.color = m.color;
          // Game review (T4) - a quality dot once runGameReview() has
          // analysed this move; absent until/unless a review has run.
          if (moveReviewData && moveReviewData[idx]) {
            var badge = document.createElement('span');
            badge.className = 'move-quality move-quality-' + moveReviewData[idx].label;
            badge.title = moveReviewData[idx].label.replace('-', ' ') + ' (' + Math.round(moveReviewData[idx].drop * 100) + '-point model swing)';
            cell.appendChild(badge);
          }
          if (boardIdx === viewIndex) cell.classList.add('viewing');
          cell.addEventListener('click', (function (idx2) {
            return function () { setViewIndex(idx2); };
          })(boardIdx));
        } else {
          cell.classList.add('empty');
        }
        moveHistoryListEl.appendChild(cell);
      }
    });

    var viewingCell = moveHistoryListEl.querySelector('.move-cell.viewing');
    if (viewingCell) {
      // Keep only the move list in view. scrollIntoView() also moved the
      // whole document on phones, hiding the turn status above the board.
      var top = viewingCell.offsetTop;
      var bottom = top + viewingCell.offsetHeight;
      if (top < moveHistoryListEl.scrollTop) moveHistoryListEl.scrollTop = top;
      else if (bottom > moveHistoryListEl.scrollTop + moveHistoryListEl.clientHeight) {
        moveHistoryListEl.scrollTop = bottom - moveHistoryListEl.clientHeight;
      }
    }
  }

  // Displays boardHistory[viewIndex] read-only. When browsing (not live),
  // the turn indicator is repurposed to say so and legal-move highlighting
  // is switched off, since clicks are disabled while browsing (see
  // onCellClick) - the players strip is left showing live elimination
  // status regardless, since that isn't tracked per-snapshot.
  function renderHistoryFrame() {
    var board = boardHistory[viewIndex];
    renderBoard(board);
    renderStatsPanel(board);
    if (isViewingLive()) {
      renderTurnIndicator();
      updateLegalMoveHighlights();
    } else {
      turnLabelEl.textContent = 'Viewing move ' + viewIndex + ' of ' + (boardHistory.length - 1);
      turnDotEl.style.background = 'transparent';
      if (turnHelpEl) turnHelpEl.textContent = 'Use the move list or arrow keys to review. Return to the latest move to continue.';
      clearLegalMoveHighlights();
    }
    renderMoveHistoryList();
    renderAnalysis(); // no-ops/clears (heatmap also needs the toggle on) unless live
  }

  function setViewIndex(idx) {
    idx = Math.max(0, Math.min(idx, boardHistory.length - 1));
    if (idx === viewIndex) return;
    viewIndex = idx;
    renderHistoryFrame();
  }

  document.addEventListener('keydown', function (e) {
    if (gameScreen.classList.contains('hidden')) return;
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setViewIndex(viewIndex - 1);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      setViewIndex(viewIndex + 1);
    }
  });

  function cellCenter(r, c) {
    var cellRect = cellEls[r][c].getBoundingClientRect();
    var wrapRect = boardWrapEl.getBoundingClientRect();
    return {
      x: cellRect.left + cellRect.width / 2 - wrapRect.left,
      y: cellRect.top + cellRect.height / 2 - wrapRect.top
    };
  }

  function delay(ms) {
    return new Promise(function (resolve) { setTimeout(resolve, ms); });
  }

  // True if any cell in this snapshot is at/over its critical mass, i.e. the
  // board is still mid-cascade and will explode again on the next wave.
  function boardHasCriticalCells(board) {
    for (var r = 0; r < board.length; r++) {
      for (var c = 0; c < board[0].length; c++) {
        if (board[r][c].count >= GL.getCriticalMass(r, c, board.length, board[0].length)) {
          return true;
        }
      }
    }
    return false;
  }

  function animateWave(step, color, epoch) {
    if (epoch !== gameEpoch) return Promise.resolve();
    step.exploded.forEach(function (pos) {
      var el = cellEls[pos.row][pos.col];
      el.classList.remove('pop');
      // eslint-disable-next-line no-unused-expressions
      void el.offsetWidth; // restart animation
      el.classList.add('pop');
      setTimeout(function () { el.classList.remove('pop'); }, POP_MS);
    });

    var flyers = step.gains.map(function (g) {
      var from = cellCenter(g.fromRow, g.fromCol);
      var to = cellCenter(g.row, g.col);
      var dot = document.createElement('div');
      dot.className = 'flying-dot';
      dot.style.background = color;
      dot.style.color = color;
      dot.style.left = from.x + 'px';
      dot.style.top = from.y + 'px';
      fxLayerEl.appendChild(dot);
      return { el: dot, to: to };
    });

    // Force layout so the browser registers the start position before we
    // change left/top, otherwise the transition won't animate.
    void fxLayerEl.offsetWidth;

    flyers.forEach(function (f) {
      f.el.style.left = f.to.x + 'px';
      f.el.style.top = f.to.y + 'px';
    });

    return delay(FLIGHT_MS).then(function () {
      flyers.forEach(function (f) { f.el.remove(); });
      // The game may have been reset mid-flight; never paint a stale board.
      if (epoch !== gameEpoch) return;
      renderBoard(step.board);
      // Don't linger on a frame that still contains cells past their critical
      // mass - those are mid-cascade states, not a position anyone can read.
      return delay(boardHasCriticalCells(step.board) ? 0 : WAVE_PAUSE_MS);
    });
  }

  function animateSteps(steps, color, epoch) {
    var chain = Promise.resolve();
    steps.forEach(function (step) {
      chain = chain.then(function () { return animateWave(step, color, epoch); });
    });
    return chain;
  }

  function showWinScreen() {
    var winner = state.players[state.winner];
    winDotEl.style.background = winner.color;
    winDotEl.style.color = winner.color;
    winTitleEl.textContent = winner.name + ' wins!';
    winScreen.classList.remove('hidden');
  }

  // Applies a move and animates it - shared by human clicks and AI turns so
  // both go through byte-for-byte the same rules application and rendering
  // path. Assumes the caller has already confirmed the move is legal.
  function commitMove(r, c) {
    clearChainPreview(); // the board is about to change under whatever was being previewed
    var movingPlayerId = state.currentPlayerIndex;
    var movingColor = playerColor(movingPlayerId);
    var result = GL.playMove(state, r, c);
    if (result.steps.length > longestChainThisGame) longestChainThisGame = result.steps.length;
    var epoch = gameEpoch;

    animating = true;
    // Suppresses the nav scrim's backdrop-filter blur for the duration of
    // this cascade (see style.css) - blurring a cell mid-explosion is
    // visibly janky, so the drawer/sidebar's scrim falls back to its flat
    // background instead if it's open (or opened) while this is true.
    document.body.classList.add('is-animating');
    // Show the dot(s) landing on the tapped cell immediately, before any explosion
    // waves animate. Skipped when the placement detonates straight away, so the
    // cell is never painted resting above its critical mass.
    if (result.steps.length === 0) {
      var preBoard = GL.cloneBoard(state.board);
      preBoard[r][c].owner = movingPlayerId;
      preBoard[r][c].count += GL.placementDots(state, movingPlayerId);
      renderCell(r, c, preBoard);
    }

    return animateSteps(result.steps, movingColor, epoch).then(function () {
      // If the game was reset while this cascade was animating, this result
      // belongs to a game that no longer exists - discard it rather than
      // overwriting the new game's state and board.
      if (epoch !== gameEpoch) return;
      var wasLive = isViewingLive();
      state = result.state;
      moveList.push({ color: movingColor, notation: toAlgebraic(r, c), seat: movingPlayerId });
      boardHistory.push(state.board);
      stateHistory.push(state);
      // If a browsed-back view was already showing an older position, leave
      // it there rather than yanking the player forward to this new move -
      // renderHistoryFrame() re-renders whatever viewIndex currently is.
      if (wasLive) viewIndex = boardHistory.length - 1;
      renderPlayersStrip();
      renderHistoryFrame();
      animating = false;
      document.body.classList.remove('is-animating');
      if (state.gameOver) {
        // Analysis-mode games are exploratory sandboxing from an arbitrary
        // (often no-AI-seat) position, not a "real" played-from-the-start
        // game - recording one would pollute Games/History's stats (games
        // played, average length, win rate vs a bot) with something that
        // was never really that. Puzzle mode is excluded from this
        // entirely differently (attemptPuzzleMove doesn't go through
        // commitMove at all), but the intent is the same.
        if (!inAnalysisMode) recordFinishedGame();
        showWinScreen();
      } else {
        maybePlayAiTurn(epoch);
      }
    });
  }

  function onCellClick(e) {
    // Clicks only ever apply to the live position - browsing past moves is read-only.
    if (animating || !state || state.gameOver || isAiTurn() || !isViewingLive()) return;
    var r = Number(e.currentTarget.dataset.row);
    var c = Number(e.currentTarget.dataset.col);
    if (!GL.isValidMove(state.board, r, c, state.currentPlayerIndex, state.players[state.currentPlayerIndex].hasMoved)) {
      // Give SOME feedback rather than doing nothing at all - a click on an
      // illegal cell (most commonly: any cell you don't already own, once
      // you've made your opening move) used to be entirely silent, which is
      // easy to mistake for the board not responding at all.
      var cellEl = e.currentTarget;
      cellEl.classList.remove('shake');
      void cellEl.offsetWidth; // restart animation
      cellEl.classList.add('shake');
      setTimeout(function () { cellEl.classList.remove('shake'); }, 300);
      return;
    }
    if (inPuzzleMode) {
      attemptPuzzleMove(r, c, e.currentTarget);
      return;
    }
    commitMove(r, c);
  }

  // Shows a coarse summary of the AI's backed-up MCTS root value and ranks
  // the candidate moves it spent the most simulations exploring.
  function renderAiInsight(insight, chosenAction) {
    var edge = insight.winProbability !== null ? Math.abs(insight.winProbability * 2 - 1) : null;
    var wording = 'evaluating';
    if (edge !== null && edge < 0.10) wording = 'sees an even position';
    else if (edge !== null && edge < 0.28) wording = 'sees a slight edge';
    else if (edge !== null && edge < 0.55) wording = 'sees a clear edge';
    else if (edge !== null) wording = 'sees a strong edge';
    aiInsightEl.textContent = 'AI ' + wording;
    aiInsightEl.classList.remove('hidden');

    var cols = state.cols;
    insight.moves.slice(0, AI_INSIGHT_TOP_N).forEach(function (m, rank) {
      var r = Math.floor(m.action / cols);
      var c = m.action % cols;
      var badge = document.createElement('div');
      badge.className = 'ai-candidate-badge' + (m.action === chosenAction ? ' chosen' : '');
      badge.textContent = m.action === chosenAction ? '✓' : String(rank + 1);
      cellEls[r][c].appendChild(badge);
    });
  }

  function clearAiInsight() {
    aiInsightEl.classList.add('hidden');
    aiInsightEl.textContent = '';
    var badges = document.querySelectorAll('.ai-candidate-badge');
    for (var i = 0; i < badges.length; i++) badges[i].remove();
  }

  // If it's currently an AI seat's turn, shows the "thinking" indicator,
  // yields to the browser so it actually paints before the blocking search
  // runs, then computes the AI's move. Rather than playing it immediately,
  // shows its coarse search summary and considered moves for a beat so
  // there's actually time to read them, then plays the move through the
  // same commitMove() path a human click uses. Recurses via commitMove's own
  // post-move check, so a run of consecutive AI seats (3p/4p games) plays
  // itself out automatically until it's the human's turn again.
  // Whether THIS move should be sampled rather than taken greedily (A5).
  // Three things have to be true, and the last two are the point: only live
  // play gets randomness. Analysis mode and puzzles must stay reproducible -
  // an analysed position has to give the same answer twice to be worth
  // analysing, and a puzzle's recorded solution is only a solution if the
  // position plays out the way it was mined. Neither currently has AI seats
  // at all (both load through decodeCwn, which makes every seat human), so
  // today these two checks can't fire; they're here so that changing that
  // later can't silently make those modes non-deterministic. The eval bar
  // and Game Review don't come through here at all - they call
  // MCTS.bestAction/runMcts directly (see renderAnalysis/runGameReview).
  //
  // Reads inPuzzleMode/inAnalysisMode, both `var`-declared further down this
  // same IIFE: hoisted, and assigned during load, which always completes
  // before any AI turn can be scheduled.
  function useOpeningTemperature() {
    return moveList.length < AI_OPENING_TEMPERATURE_PLIES && !inAnalysisMode && !inPuzzleMode;
  }

  function maybePlayAiTurn(epoch) {
    if (!isAiTurn() || state.gameOver) return;
    if (showAiInsight()) aiThinkingEl.classList.remove('hidden');
    setTimeout(function () {
      if (epoch !== gameEpoch) return; // game was reset while we were waiting to start
      var root = MCTS.runMcts(state, state.players[state.currentPlayerIndex].aiWeights, AI_SIMULATIONS);
      var action = useOpeningTemperature() ? MCTS.sampleActionByVisits(root) : MCTS.bestAction(root);
      aiThinkingEl.classList.add('hidden');
      if (epoch !== gameEpoch || action === null) return;

      var r = Math.floor(action / state.cols);
      var c = action % state.cols;

      if (!showAiInsight()) {
        commitMove(r, c);
        return;
      }

      renderAiInsight(MCTS.rootInsight(root), action);

      setTimeout(function () {
        clearAiInsight();
        if (epoch !== gameEpoch) return; // game was reset while the insight was on screen
        commitMove(r, c);
      }, AI_INSIGHT_DISPLAY_MS);
    }, THINKING_YIELD_MS);
  }

  // Abandons any cascade still animating from a previous game, so it cannot
  // paint onto or overwrite the game that replaces it.
  function resetAnimationState() {
    gameEpoch++;
    animating = false;
    document.body.classList.remove('is-animating');
    fxLayerEl.innerHTML = '';
    aiThinkingEl.classList.add('hidden');
    clearAiInsight();
    clearTimeout(longPressTimer);
    longPressFiredForTouch = false;
    chainPreviewCells = []; // old cells are about to be discarded by buildBoardDom anyway
    // Puzzle mode (T10) is specific to whatever screen openPuzzle() set up -
    // any other way of (re)entering the game screen (new game, replay,
    // import) must not leave it active. openPuzzle() re-enables it itself,
    // immediately after calling this.
    inPuzzleMode = false;
    currentPuzzle = null;
    if (puzzleFeedbackEl) puzzleFeedbackEl.classList.add('hidden');
    // Same reasoning as inPuzzleMode above - openAnalysis() re-enables it
    // immediately after calling this.
    inAnalysisMode = false;
  }

  // Whichever weights/version-info an AI seat actually plays with: its own
  // explicit pick if that finished loading, otherwise the eagerly-bundled
  // default - covers both "never picked one" (aiVersionIteration is null)
  // and "picked one but its fetch hadn't resolved yet" (falls back rather
  // than leaving a seat with no weights at all).
  function resolveAiWeightsForPlayer(p) {
    if (p.aiVersionIteration != null && versionWeightsCache[p.aiVersionIteration]) {
      return { weights: versionWeightsCache[p.aiVersionIteration], info: versionInfoByIteration[p.aiVersionIteration] };
    }
    return { weights: window.AI_WEIGHTS, info: window.AI_VERSION };
  }

  // Building the game itself (startGameNow) is synchronous, same as before -
  // but an AI seat's chosen version might still be fetching (picked just
  // before hitting Start Game, or pre-fetch failed/is slow). This waits for
  // every seat's own pick to be ready first, so a seat never silently starts
  // on the wrong (default) network because of a race.
  function startGame() {
    if (modelLoadErrorEl) modelLoadErrorEl.classList.add('hidden');
    var neededIterations = [];
    for (var i = 0; i < setup.numPlayers; i++) {
      var p = setup.players[i];
      if (p.isAI && p.aiVersionIteration != null && !versionWeightsCache[p.aiVersionIteration]) {
        neededIterations.push(p.aiVersionIteration);
      }
    }

    if (neededIterations.length === 0) {
      startGameNow();
      return;
    }

    startGameBtn.disabled = true;
    var originalLabel = startGameBtn.textContent;
    startGameBtn.textContent = 'Loading AI…';
    Promise.all(neededIterations.map(ensureVersionWeightsLoaded)).then(function () {
      startGameBtn.disabled = false;
      startGameBtn.textContent = originalLabel;
      startGameNow();
    }).catch(function () {
      startGameBtn.disabled = false;
      startGameBtn.textContent = 'Retry loading opponent';
      if (modelLoadErrorEl) {
        modelLoadErrorEl.textContent = 'That opponent could not be loaded. Check your connection, then retry or choose Latest.';
        modelLoadErrorEl.classList.remove('hidden');
      }
    });
  }

  function startGameNow() {
    resetAnimationState();
    var game = GL.createGame(setup.numPlayers);
    for (var i = 0; i < setup.numPlayers; i++) {
      game.players[i].name = setup.players[i].name;
      game.players[i].color = setup.players[i].color;
      game.players[i].isAI = setup.players[i].isAI;
      if (setup.players[i].isAI) {
        var resolved = resolveAiWeightsForPlayer(setup.players[i]);
        game.players[i].aiWeights = resolved.weights;
        game.players[i].aiVersionInfo = resolved.info;
      }
    }
    state = game;
    boardHistory = [state.board];
    stateHistory = [state];
    quickAnalysisCache = [];
    moveList = [];
    viewIndex = 0;
    gameStartCwn = GL.encodeCwn(state);
    longestChainThisGame = 0;
    moveReviewData = null;
    buildBoardDom(state.rows, state.cols);
    renderBoard(state.board);
    renderTurnIndicator();
    renderPlayersStrip();
    renderStatsPanel();
    renderMoveHistoryList();
    updateLegalMoveHighlights();
    renderAnalysis();
    // Screen transition happens before anything else below that could throw -
    // if it does, the player still reaches a playable board instead of
    // getting stuck on the setup screen.
    showScreen('game');
    // Every other AI turn is kicked off reactively, from inside commitMove()
    // after a preceding move - but the very first turn of a new game has no
    // preceding move to react to. Without this, an AI seated at seat 0 would
    // never play at all, and since it's not the human's turn either, the
    // game would just sit there looking stuck.
    maybePlayAiTurn(gameEpoch);
  }

  function backToSetup() {
    // Checked here, before resetAnimationState(), rather than left to
    // showScreen('setup')'s own guard below - resetAnimationState() bumps
    // gameEpoch, which abandons any in-flight animation/AI-turn promise
    // chain via their own epoch checks. Running that BEFORE the user has
    // actually confirmed leaving would silently drop an in-progress move
    // even if they go on to decline.
    if (!confirmLeaveGameIfNeeded()) return false;
    resetAnimationState();
    return showScreen('setup', true);
  }

  // ---------- Local game history (T7) ----------
  // Everything here stays on-device (localStorage) - nothing is sent
  // anywhere, matching the "static site, no backend" constraint.
  var HISTORY_STORAGE_KEY = 'colourwars-history';
  var HISTORY_MAX_GAMES = 200; // a soft cap so localStorage can't grow forever

  function loadGameHistory() {
    try {
      var raw = localStorage.getItem(HISTORY_STORAGE_KEY);
      var parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch (e) {
      return []; // private mode, corrupted data, etc. - just start fresh
    }
  }

  function saveGameHistory(list) {
    try {
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(list.slice(-HISTORY_MAX_GAMES)));
    } catch (e) { /* private mode / storage full - the game itself still works fine */ }
  }

  // Called once from commitMove() exactly when state.gameOver newly becomes
  // true - records everything a replay needs (T6's startCwn + moves) plus
  // the summary fields T7's stats are computed from.
  function recordFinishedGame() {
    var players = state.players.map(function (p) {
      return {
        name: p.name,
        isAI: !!p.isAI,
        aiIteration: (p.isAI && p.aiVersionInfo) ? p.aiVersionInfo.iteration : null
      };
    });
    var entry = {
      date: new Date().toISOString(),
      numPlayers: players.length,
      players: players,
      winnerIndex: state.winner,
      totalMoves: state.totalMoves,
      longestChain: longestChainThisGame,
      startCwn: gameStartCwn,
      moves: moveList.map(function (m) { return m.notation; })
    };
    var history = loadGameHistory();
    history.push(entry);
    saveGameHistory(history);
  }

  function formatOpponents(entry) {
    return entry.players.map(function (p, i) {
      var label = p.name + (p.isAI ? (' (AI' + (p.aiIteration != null ? ' iter ' + p.aiIteration : '') + ')') : '');
      return (i === entry.winnerIndex) ? label + ' ★' : label; // star marks the winner
    }).join(' vs ');
  }

  // Win rate per bot (T7): only counts games with exactly one AI seat, since
  // "did the human(s) beat this bot" isn't well-defined once there are
  // several AI opponents at once or none at all - grouped by iteration
  // because that's the actual variable being compared (see the per-seat
  // version picker), not by name (every AI seat is just "Player N").
  function computeHistoryStats(history) {
    var byBot = {}; // iteration -> {wins, total}
    var totalMoves = 0;
    var longestChain = 0;
    var longestChainDate = null;
    history.forEach(function (entry) {
      totalMoves += entry.totalMoves;
      if (entry.longestChain > longestChain) {
        longestChain = entry.longestChain;
        longestChainDate = entry.date;
      }
      var aiSeats = entry.players
        .map(function (p, i) { return { p: p, i: i }; })
        .filter(function (x) { return x.p.isAI; });
      if (aiSeats.length === 1) {
        var bot = aiSeats[0];
        var key = (bot.p.aiIteration != null) ? String(bot.p.aiIteration) : 'unknown';
        if (!byBot[key]) byBot[key] = { wins: 0, total: 0 };
        byBot[key].total++;
        if (entry.winnerIndex !== bot.i) byBot[key].wins++; // a non-AI seat won
      }
    });
    return {
      gamesPlayed: history.length,
      avgMoves: history.length ? (totalMoves / history.length) : 0,
      longestChain: longestChain,
      longestChainDate: longestChainDate,
      byBot: byBot
    };
  }

  function renderHistoryScreen() {
    var history = loadGameHistory();
    var stats = computeHistoryStats(history);

    historyStatsPanelEl.innerHTML = '';
    var lines = [
      'Games played: ' + stats.gamesPlayed,
      'Average game length: ' + (stats.gamesPlayed ? Math.round(stats.avgMoves) + ' moves' : '–'),
      'Longest chain: ' + (stats.gamesPlayed ? stats.longestChain + ' waves' : '–')
    ];
    var botKeys = Object.keys(stats.byBot);
    if (botKeys.length > 0) {
      botKeys.sort(function (a, b) { return Number(a) - Number(b); }).forEach(function (key) {
        var b = stats.byBot[key];
        var pct = Math.round((b.wins / b.total) * 100);
        lines.push('Win rate vs iter ' + key + ': ' + pct + '% (' + b.wins + '/' + b.total + ')');
      });
    }
    lines.forEach(function (line) {
      var row = document.createElement('div');
      row.className = 'stat-line';
      row.textContent = line;
      historyStatsPanelEl.appendChild(row);
    });

    historyListEl.innerHTML = '';
    if (history.length === 0) {
      var empty = document.createElement('div');
      empty.className = 'history-empty';
      empty.textContent = 'No games played yet.';
      historyListEl.appendChild(empty);
      return;
    }
    history.slice().reverse().forEach(function (entry) {
      var row = document.createElement('button');
      row.type = 'button';
      row.className = 'history-row';

      var top = document.createElement('div');
      top.className = 'history-row-top';
      var opp = document.createElement('span');
      opp.textContent = formatOpponents(entry);
      top.appendChild(opp);
      row.appendChild(top);

      var meta = document.createElement('div');
      meta.className = 'history-row-meta';
      var when = new Date(entry.date);
      meta.textContent = when.toLocaleDateString() + ' · ' + entry.totalMoves + ' moves · longest chain ' + entry.longestChain;
      row.appendChild(meta);

      row.addEventListener('click', function () {
        try {
          var replay = replayGameFromExport(entry.startCwn, entry.moves);
          loadGameFromReplay(replay);
        } catch (e) {
          window.alert('Could not replay this game: ' + e.message);
        }
      });

      historyListEl.appendChild(row);
    });
  }

  function openHistory() {
    renderHistoryScreen();
    return showScreen('history');
  }

  function closeHistory() {
    showScreen('setup');
  }

  // ---------- Rules (T9) ----------
  function openRules() {
    return showScreen('rules');
  }

  function closeRules() {
    showScreen('setup');
  }

  // ---------- Settings ----------
  // Device-local preferences only - static site, no account/backend to sync
  // them to. Each control here writes straight through to the same
  // variable/localStorage key/checkbox that already drives the actual
  // behaviour elsewhere, rather than introducing a second copy of that
  // state just for this screen.
  var AI_SIMULATIONS_KEY = 'colourwars-ai-simulations';
  var AI_INSIGHT_DEFAULT_KEY = 'colourwars-ai-insight-default';
  var POLICY_HEATMAP_DEFAULT_KEY = 'colourwars-policy-heatmap-default';

  var THINK_TIME_PRESETS = [
    { id: 'fast', label: 'Fast', simulations: 15 },
    { id: 'normal', label: 'Normal', simulations: 30 },
    { id: 'strong', label: 'Strong', simulations: 150 }
  ];

  function getStoredThinkTimePreset() {
    try {
      var raw = localStorage.getItem(AI_SIMULATIONS_KEY);
      var found = THINK_TIME_PRESETS.filter(function (p) { return String(p.simulations) === raw; })[0];
      return found || THINK_TIME_PRESETS[1]; // Normal
    } catch (e) { return THINK_TIME_PRESETS[1]; }
  }
  function setStoredThinkTimeSimulations(sims) {
    try { localStorage.setItem(AI_SIMULATIONS_KEY, String(sims)); } catch (e) { /* private mode etc. */ }
  }

  // AI_SIMULATIONS (declared near the top of this file, default 30) is a
  // plain var read at the moment each AI turn actually searches -
  // reassigning it here (and again live from this screen below) takes
  // effect on the very next AI move, no reload or restart needed.
  AI_SIMULATIONS = getStoredThinkTimePreset().simulations;

  function getStoredAiInsightDefault() {
    try {
      var v = localStorage.getItem(AI_INSIGHT_DEFAULT_KEY);
      return v === null ? true : v === 'true'; // true matches the checkbox's own default (checked) markup
    } catch (e) { return true; }
  }
  function setStoredAiInsightDefault(v) {
    try { localStorage.setItem(AI_INSIGHT_DEFAULT_KEY, v ? 'true' : 'false'); } catch (e) { /* private mode etc. */ }
  }
  function getStoredPolicyHeatmapDefault() {
    try { return localStorage.getItem(POLICY_HEATMAP_DEFAULT_KEY) === 'true'; } catch (e) { return false; }
  }
  function setStoredPolicyHeatmapDefault(v) {
    try { localStorage.setItem(POLICY_HEATMAP_DEFAULT_KEY, v ? 'true' : 'false'); } catch (e) { /* private mode etc. */ }
  }

  // Applied once here so a stored preference takes effect on the setup
  // screen's own checkboxes from the very first paint, not just after a
  // visit to Settings.
  if (aiInsightToggleInputEl) aiInsightToggleInputEl.checked = getStoredAiInsightDefault();
  if (policyHeatmapToggleInputEl) policyHeatmapToggleInputEl.checked = getStoredPolicyHeatmapDefault();

  var settingsThemeButtonsEl = document.getElementById('settings-theme-buttons');
  var settingsThinkTimeButtonsEl = document.getElementById('settings-think-time-buttons');
  var settingsAiInsightDefaultInput = document.getElementById('settings-ai-insight-default-input');
  var settingsPolicyHeatmapDefaultInput = document.getElementById('settings-policy-heatmap-default-input');
  var clearLocalDataBtn = document.getElementById('clear-local-data-btn');
  var backFromSettingsBtn = document.getElementById('back-from-settings-btn');

  function renderSettingsThemeButtons() {
    if (!settingsThemeButtonsEl) { warnMissingScreenElement('renderSettingsThemeButtons', 'settings-theme-buttons'); return; }
    settingsThemeButtonsEl.innerHTML = '';
    var current = document.documentElement.getAttribute('data-theme-choice') || 'system';
    THEME_OPTIONS.forEach(function (opt, index) {
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'theme-choice';
      btn.setAttribute('role', 'radio');
      btn.setAttribute('aria-checked', opt.id === current ? 'true' : 'false');
      btn.setAttribute('aria-label', opt.label + ': ' + opt.note);
      btn.tabIndex = opt.id === current ? 0 : -1;
      btn.innerHTML = '<span class="theme-choice-name"></span><span class="theme-choice-note"></span><span class="theme-swatches" aria-hidden="true"></span>';
      btn.querySelector('.theme-choice-name').textContent = opt.label;
      btn.querySelector('.theme-choice-note').textContent = opt.note;
      var swatches = btn.querySelector('.theme-swatches');
      opt.preview.forEach(function (color) {
        var swatch = document.createElement('i');
        swatch.style.setProperty('--preview-color', color);
        swatches.appendChild(swatch);
      });
      btn.addEventListener('click', function () {
        applyTheme(opt.id);
        setStoredTheme(opt.id);
        renderSettingsThemeButtons();
      });
      btn.addEventListener('keydown', function (event) {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight' && event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
        event.preventDefault();
        var delta = (event.key === 'ArrowLeft' || event.key === 'ArrowUp') ? -1 : 1;
        var next = (index + delta + THEME_OPTIONS.length) % THEME_OPTIONS.length;
        applyTheme(THEME_OPTIONS[next].id);
        setStoredTheme(THEME_OPTIONS[next].id);
        renderSettingsThemeButtons();
        settingsThemeButtonsEl.children[next].focus();
      });
      settingsThemeButtonsEl.appendChild(btn);
    });
  }

  function renderSettingsThinkTimeButtons() {
    if (!settingsThinkTimeButtonsEl) { warnMissingScreenElement('renderSettingsThinkTimeButtons', 'settings-think-time-buttons'); return; }
    settingsThinkTimeButtonsEl.innerHTML = '';
    var current = getStoredThinkTimePreset();
    THINK_TIME_PRESETS.forEach(function (preset) {
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = preset.label;
      if (preset.id === current.id) btn.classList.add('active');
      btn.addEventListener('click', function () {
        AI_SIMULATIONS = preset.simulations;
        setStoredThinkTimeSimulations(preset.simulations);
        renderSettingsThinkTimeButtons();
      });
      settingsThinkTimeButtonsEl.appendChild(btn);
    });
  }

  function renderSettingsScreen() {
    renderSettingsThemeButtons();
    renderSettingsThinkTimeButtons();
    if (settingsAiInsightDefaultInput) settingsAiInsightDefaultInput.checked = getStoredAiInsightDefault();
    if (settingsPolicyHeatmapDefaultInput) settingsPolicyHeatmapDefaultInput.checked = getStoredPolicyHeatmapDefault();
  }

  if (settingsAiInsightDefaultInput) {
    settingsAiInsightDefaultInput.addEventListener('change', function () {
      setStoredAiInsightDefault(this.checked);
      if (aiInsightToggleInputEl) aiInsightToggleInputEl.checked = this.checked;
    });
  }
  if (settingsPolicyHeatmapDefaultInput) {
    settingsPolicyHeatmapDefaultInput.addEventListener('change', function () {
      setStoredPolicyHeatmapDefault(this.checked);
      if (policyHeatmapToggleInputEl) policyHeatmapToggleInputEl.checked = this.checked;
    });
  }

  function openSettings() {
    renderSettingsScreen();
    return showScreen('settings');
  }
  function closeSettings() {
    showScreen('setup');
  }
  if (backFromSettingsBtn) backFromSettingsBtn.addEventListener('click', closeSettings);

  if (clearLocalDataBtn) {
    clearLocalDataBtn.addEventListener('click', function () {
      if (!window.confirm('Clear all local data on this device? This removes your theme, AI defaults and local game history, and cannot be undone.')) return;
      [THEME_STORAGE_KEY, SIDEBAR_COLLAPSED_KEY, HISTORY_STORAGE_KEY, AI_SIMULATIONS_KEY, AI_INSIGHT_DEFAULT_KEY, POLICY_HEATMAP_DEFAULT_KEY].forEach(function (key) {
        try { localStorage.removeItem(key); } catch (e) { /* private mode etc. */ }
      });
      location.reload();
    });
  }

  // ---------- Daily puzzle (T10) ----------
  // js/puzzles.json is mined offline by python -m colourwars.mine_puzzles
  // (a standalone script, separate from the training/eval pipeline) - each
  // entry is {cwn, solution, before, after} where "before"/"after" are the
  // mover's own win probability (per a real MCTS search) immediately before
  // and after the solution move. Fetched the same way as
  // js/ai/versions/index.json - if it 404s or the fetch is blocked (plain
  // file:// pages), the button just never appears rather than erroring.
  var puzzles = [];
  var inPuzzleMode = false;
  var currentPuzzle = null;
  var puzzleSolved = false;

  fetch('js/puzzles.json')
    .then(function (res) { return res.ok ? res.json() : []; })
    .then(function (list) {
      puzzles = Array.isArray(list) ? list : [];
      renderNav(); // Puzzle nav item is entirely absent while puzzles.length === 0
    })
    .catch(function () { /* no puzzles yet / fetch blocked - nav item stays absent */ });

  // Deterministic by UTC calendar date - same puzzle for everyone on the
  // same day, cycling through the bank once it's been exhausted (the bank
  // grows over time simply by re-running mine_puzzles.py for longer).
  function todaysPuzzle() {
    if (puzzles.length === 0) return null;
    var dayIndex = Math.floor(Date.now() / 86400000);
    return puzzles[dayIndex % puzzles.length];
  }

  function openPuzzle() {
    var puzzle = todaysPuzzle();
    if (!puzzle) return;
    // Checked before any of the state-overwriting work below, not left to
    // showScreen('game')'s own guard at the end - that guard is exempt for
    // name==='game' precisely because it can't tell "same live game" from
    // "about to replace it", so callers that replace `state` themselves
    // have to ask first, before touching anything.
    if (!confirmLeaveGameIfNeeded()) return false;
    resetAnimationState();
    var decoded = GL.decodeCwn(puzzle.cwn);
    state = decoded;
    boardHistory = [state.board];
    stateHistory = [state];
    quickAnalysisCache = [];
    moveList = [];
    viewIndex = 0;
    gameStartCwn = puzzle.cwn;
    longestChainThisGame = 0;
    moveReviewData = null;
    inPuzzleMode = true;
    currentPuzzle = puzzle;
    puzzleSolved = false;

    buildBoardDom(state.rows, state.cols);
    renderPlayersStrip();
    renderHistoryFrame();
    turnLabelEl.textContent = 'Find ' + state.players[state.currentPlayerIndex].name + "'s winning move!";
    turnDotEl.style.background = playerColor(state.currentPlayerIndex);
    if (puzzleFeedbackEl) {
      puzzleFeedbackEl.textContent = '';
      puzzleFeedbackEl.classList.remove('hidden');
    }
    return showScreen('game', true);
  }

  function attemptPuzzleMove(r, c, cellEl) {
    if (puzzleSolved || !currentPuzzle) return;
    var notation = toAlgebraic(r, c);
    if (notation === currentPuzzle.solution) {
      puzzleSolved = true;
      if (puzzleFeedbackEl) puzzleFeedbackEl.textContent = 'Solved! ' + notation + ' was the move.';
      var movingColor = playerColor(state.currentPlayerIndex);
      var result = GL.playMove(state, r, c);
      var epoch = gameEpoch;
      animateSteps(result.steps, movingColor, epoch).then(function () {
        if (epoch !== gameEpoch) return;
        state = result.state;
        renderBoard(state.board);
        renderPlayersStrip();
      });
    } else {
      if (puzzleFeedbackEl) puzzleFeedbackEl.textContent = 'Not quite - try again.';
      if (cellEl) {
        cellEl.classList.remove('shake');
        void cellEl.offsetWidth;
        cellEl.classList.add('shake');
        setTimeout(function () { cellEl.classList.remove('shake'); }, 300);
      }
    }
  }

  // ---------- Analysis mode ----------
  // A launcher action, not a screen of its own - see ROUTE_FOR_SCREEN's
  // comment. Loads an arbitrary position (pasted CWN, or a full share
  // link - shareCurrentPosition()'s own output is exactly the latter) onto
  // an ordinary, fully-human-seats game screen (decodeCwn's default), so
  // playing forward from it is just normal play - the one real difference
  // is renderAnalysis() staying live while browsing past moves instead of
  // only for the live position (see there). Branching from a browsed-back
  // point is deliberately NOT supported here either, same as everywhere
  // else in the game (T5, explicitly deferred) - you can only continue
  // forward from the actual latest position.
  var inAnalysisMode = false;

  // Accepts either a bare CWN string or a full share link (shareCurrentPosition's
  // own "...?cwn=<encoded>" output) - a player pasting a URL shouldn't have
  // to manually extract the query param first.
  function extractCwnFromInput(text) {
    text = text.trim();
    var idx = text.indexOf('?cwn=');
    if (idx === -1) return text || null;
    var after = text.slice(idx + 5);
    var amp = after.indexOf('&');
    if (amp !== -1) after = after.slice(0, amp);
    try {
      return decodeURIComponent(after);
    } catch (e) {
      return null;
    }
  }

  // Puts an ALREADY-DECODED position on screen in Analysis mode. Split out
  // of openAnalysis() for A4: a `?cwn=...&mode=analysis` link has to reach
  // this same state without the prompt, and must reach it through the same
  // code rather than a second hand-rolled copy of these assignments - the
  // whole point of the link is that it lands in the same Analysis mode the
  // menu action produces.
  //
  // Does NOT ask confirmLeaveGameIfNeeded() - both callers have to ask
  // earlier than this (before they decode, see openAnalysis) or not at all
  // (the bootstrap, where `state` is still undefined and there is nothing
  // to lose), so asking here would either double-prompt or be too late.
  // Same reason loadGameFromReplay()'s check lives at its own top.
  function loadPositionForAnalysis(cwn, decoded) {
    resetAnimationState();
    inAnalysisMode = true;
    state = decoded;
    boardHistory = [state.board];
    stateHistory = [state];
    quickAnalysisCache = [];
    moveList = [];
    viewIndex = 0;
    gameStartCwn = cwn;
    longestChainThisGame = 0;
    moveReviewData = null;
    buildBoardDom(state.rows, state.cols);
    renderPlayersStrip();
    renderHistoryFrame();
    return showScreen('game', true);
  }

  function openAnalysis() {
    // Asked before the prompt, not after - no point making someone paste a
    // whole position only to then ask if they want to lose their current
    // game. Checked here rather than left to showScreen('game')'s own
    // guard for the same reason as openPuzzle(): this replaces `state`
    // itself before it would ever reach that call.
    if (!confirmLeaveGameIfNeeded()) return false;
    var input = window.prompt('Paste a Colour Wars position (CWN string or share link) to analyse:');
    if (!input) return false;
    // extractCwnFromInput() already stops at the first '&', so pasting a
    // "Share for analysis" link (?cwn=...&mode=analysis) into this prompt
    // works and does not smuggle the mode param into the CWN string.
    var cwn = extractCwnFromInput(input);
    if (!cwn) { window.alert('Could not find a position in that text.'); return false; }
    var decoded;
    try {
      decoded = GL.decodeCwn(cwn);
    } catch (e) {
      window.alert('Could not load that position: ' + e.message);
      return false;
    }
    return loadPositionForAnalysis(cwn, decoded);
  }

  // ---------- Share / export / import (T6: CWN) ----------

  // Clipboard writes need a secure context and, in some browsers, a fresh
  // user gesture - both true for a direct button click, but this is
  // best-effort regardless: any failure (unsupported browser, blocked
  // permission, plain file:// testing) falls back to a prompt() dialog with
  // the text pre-filled and selected, so it's always at least copyable by hand.
  function copyToClipboardOrPrompt(text, promptMessage) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () {
        showToast('Copied to clipboard');
      }).catch(function () {
        window.prompt(promptMessage, text);
      });
    } else {
      window.prompt(promptMessage, text);
    }
  }

  // The one place a share link's shape is defined, so the two actions below
  // cannot drift into producing differently-encoded links for the same
  // position. `mode` is omitted entirely for a plain share rather than
  // written as some default value: a bare ?cwn= link is the format that is
  // already out in the world in people's messages and bookmarks, and it has
  // to keep meaning exactly what it means today.
  function shareLinkForCurrentPosition(mode) {
    var cwn = GL.encodeCwn(state);
    var url = location.origin + location.pathname + '?cwn=' + encodeURIComponent(cwn);
    return mode ? url + '&mode=' + encodeURIComponent(mode) : url;
  }

  function shareCurrentPosition() {
    if (!state) return;
    copyToClipboardOrPrompt(shareLinkForCurrentPosition(null),
      'Link to this position (copied to your clipboard if supported):');
  }

  // A4: the same position, landing in Analysis mode instead of as a live
  // game. Worth its own action rather than a note telling people to paste
  // the plain link into the Analysis prompt, because the recipient is the
  // one who has to do that, and they are exactly the person who does not
  // yet know which mode the sender meant.
  function shareCurrentPositionForAnalysis() {
    if (!state) return;
    copyToClipboardOrPrompt(shareLinkForCurrentPosition('analysis'),
      'Link to analyse this position (copied to your clipboard if supported):');
  }

  function exportCurrentGame() {
    if (!state || !gameStartCwn) return;
    var payload = {
      format: 'colourwars-game-v1',
      startPosition: gameStartCwn,
      moves: moveList.map(function (m) { return m.notation; })
    };
    copyToClipboardOrPrompt(JSON.stringify(payload),
      'Game export (copied to your clipboard if supported) - paste this to import elsewhere:');
  }

  // Rebuilds a full game from a CWN starting position plus a list of
  // algebraic-notation moves by replaying each one for real through
  // GL.playMove - the same rules application the live game already uses,
  // so an imported game can never diverge from what actually happened.
  function replayGameFromExport(startPosition, moves) {
    var startState = GL.decodeCwn(startPosition);
    var replayState = startState;
    var replayBoardHistory = [startState.board];
    var replayStateHistory = [startState];
    var replayMoveList = [];
    var longestChain = 0;
    for (var i = 0; i < moves.length; i++) {
      var coord = fromAlgebraic(moves[i], startState.rows);
      var mover = replayState.currentPlayerIndex;
      var color = replayState.players[mover].color;
      var result = GL.playMove(replayState, coord.row, coord.col);
      if (result.state === replayState) {
        throw new Error('move ' + (i + 1) + ' ("' + moves[i] + '") is illegal from the position reached so far');
      }
      if (result.steps.length > longestChain) longestChain = result.steps.length;
      replayState = result.state;
      replayBoardHistory.push(replayState.board);
      replayStateHistory.push(replayState);
      replayMoveList.push({ color: color, notation: moves[i], seat: mover });
    }
    return {
      state: replayState, boardHistory: replayBoardHistory, stateHistory: replayStateHistory,
      moveList: replayMoveList, startCwn: startPosition, longestChain: longestChain
    };
  }

  // Shared by importGame() and the ?cwn= share-link check at the bottom of
  // this file: puts an already-built {state, boardHistory, moveList,
  // startCwn} on screen the same way startGameNow() does. There's no
  // setup.players to read names/colours/AI seats from here - the imported
  // or shared state already carries its own (decodeCwn's defaults: every
  // seat human, standard names/colours - CWN encodes a position, not which
  // seats are AI or which checkpoint they use).
  function loadGameFromReplay(replay) {
    // Checked here, first - this is the shared entry point for Import, a
    // Games/Home history-row click, and the bootstrap ?cwn= load. The
    // bootstrap call is naturally exempt without any special-casing:
    // `state` is still undefined at that point, so isGameInProgress() (and
    // so confirmLeaveGameIfNeeded()) is false regardless.
    if (!confirmLeaveGameIfNeeded()) return false;
    resetAnimationState();
    state = replay.state;
    boardHistory = replay.boardHistory;
    // The bare ?cwn= share-link path builds a replay object with no
    // per-ply state history (there's no move list to derive one from, just
    // a single position) - [state] is the correct (and only sensible)
    // one-entry history there too.
    stateHistory = replay.stateHistory || [replay.state];
    quickAnalysisCache = [];
    moveList = replay.moveList;
    viewIndex = boardHistory.length - 1;
    gameStartCwn = replay.startCwn;
    // The share-link path (see below) builds a replay object with no
    // "longestChain" field (there's no move history to derive it from, just
    // a bare position) - 0 is the correct starting value there too.
    longestChainThisGame = replay.longestChain || 0;
    moveReviewData = null;
    buildBoardDom(state.rows, state.cols);
    renderPlayersStrip();
    renderHistoryFrame();
    showScreen('game', true);
    maybePlayAiTurn(gameEpoch);
    return true;
  }

  function importGame() {
    var text = window.prompt('Paste a Colour Wars game export:');
    if (!text) return;
    var payload;
    try {
      payload = JSON.parse(text);
    } catch (e) {
      window.alert('That is not valid game-export JSON.');
      return;
    }
    if (!payload || payload.format !== 'colourwars-game-v1' ||
        typeof payload.startPosition !== 'string' || !Array.isArray(payload.moves)) {
      window.alert('Unrecognized game export format.');
      return;
    }
    var replay;
    try {
      replay = replayGameFromExport(payload.startPosition, payload.moves);
    } catch (e) {
      window.alert('Could not replay this game: ' + e.message);
      return;
    }
    loadGameFromReplay(replay);
  }

  startGameBtn.addEventListener('click', startGame);
  playAgainBtn.addEventListener('click', backToSetup);
  // Guarded the same way as other optional elements throughout this file -
  // a stale cached copy of index.html from before these buttons existed
  // must not crash the rest of setup.
  if (shareBtn) shareBtn.addEventListener('click', shareCurrentPosition);
  if (shareAnalysisBtn) shareAnalysisBtn.addEventListener('click', shareCurrentPositionForAnalysis);
  if (exportGameBtn) exportGameBtn.addEventListener('click', exportCurrentGame);
  if (importGameBtn) importGameBtn.addEventListener('click', importGame);
  if (backFromHistoryBtn) backFromHistoryBtn.addEventListener('click', closeHistory);
  if (backFromRulesBtn) backFromRulesBtn.addEventListener('click', closeRules);
  if (reviewGameBtn) {
    reviewGameBtn.addEventListener('click', function () {
      // showWinScreen() never hides game-screen underneath (win-screen is a
      // fixed-position overlay) - hiding it just reveals the board that's
      // already there, exactly as the game ended.
      winScreen.classList.add('hidden');
      runGameReview();
    });
  }
  if (clearHistoryBtn) {
    clearHistoryBtn.addEventListener('click', function () {
      if (window.confirm('Clear all local game history? This cannot be undone.')) {
        saveGameHistory([]);
        renderHistoryScreen();
      }
    });
  }

  // ---------- Home ----------
  // The logo's destination and the actual default landing page (see
  // index.html - home-screen starts unhidden, setup-screen starts hidden,
  // the reverse of before this screen existed). Every field here reads data
  // that already exists elsewhere (in-memory game state, local history, the
  // ladder helpers used by Bots) rather than tracking anything new just for
  // this screen, and is hidden entirely when there's nothing to show.
  var homeContinueFieldEl = document.getElementById('home-continue-field');
  var homeContinueBtn = document.getElementById('home-continue-btn');
  var homePuzzleFieldEl = document.getElementById('home-puzzle-field');
  var homePuzzleBtn = document.getElementById('home-puzzle-btn');
  var homeLadderFieldEl = document.getElementById('home-ladder-field');
  var homeLadderPanelEl = document.getElementById('home-ladder-panel');
  var homeRecentFieldEl = document.getElementById('home-recent-field');
  var homeRecentListEl = document.getElementById('home-recent-list');
  var homePlayBtn = document.getElementById('home-play-btn');
  var homeBotsBtn = document.getElementById('home-bots-btn');
  var homeRulesBtn = document.getElementById('home-rules-btn');
  var homeNoticeEl = document.getElementById('home-notice');

  function renderHome() {
    // Deliberately NOT isGameInProgress() - that helper also requires the
    // board to be the screen currently on-screen, which by definition it
    // never is while Home itself is showing. This only cares whether
    // there's an unfinished game sitting in memory to resume.
    var inProgress = !!state && !state.gameOver;
    if (homeContinueFieldEl) homeContinueFieldEl.classList.toggle('hidden', !inProgress);

    var hasPuzzle = puzzles.length > 0;
    if (homePuzzleFieldEl) homePuzzleFieldEl.classList.toggle('hidden', !hasPuzzle);

    var ladder = ladderVersionsAscending();
    if (homeLadderPanelEl && ladder.length > 0) {
      // Every bot is playable immediately (no unlock gating), so this shows
      // an achievement instead of a progress gate: the strongest one you've
      // actually beaten at least once, per computeHistoryStats' per-bot win
      // tracking - highest rank with a recorded win, not highest rank
      // available to play.
      var stats = computeHistoryStats(loadGameHistory());
      var bestRank = -1;
      ladder.forEach(function (v, i) {
        var record = stats.byBot[String(v.iteration)];
        if (record && record.wins > 0) bestRank = i;
      });
      if (homeLadderFieldEl) homeLadderFieldEl.classList.toggle('hidden', bestRank < 0);
      var tier = bestRank >= 0 ? botTierForRank(bestRank) : null;
      homeLadderPanelEl.innerHTML = '';
      var row = document.createElement('div');
      row.className = 'stat-line';
      row.textContent = tier
        ? 'Strongest bot beaten: ' + tier.avatar + ' ' + tier.name
        : '';
      homeLadderPanelEl.appendChild(row);
    } else if (homeLadderFieldEl) {
      homeLadderFieldEl.classList.add('hidden');
    }

    var history = loadGameHistory();
    if (homeRecentFieldEl) homeRecentFieldEl.classList.toggle('hidden', history.length === 0);
    if (homeRecentListEl) {
      homeRecentListEl.innerHTML = '';
      history.slice(-3).reverse().forEach(function (entry) {
        var r = document.createElement('button');
        r.type = 'button';
        r.className = 'history-row';
        var top = document.createElement('div');
        top.className = 'history-row-top';
        var opp = document.createElement('span');
        opp.textContent = formatOpponents(entry);
        top.appendChild(opp);
        r.appendChild(top);
        var meta = document.createElement('div');
        meta.className = 'history-row-meta';
        meta.textContent = new Date(entry.date).toLocaleDateString() + ' · ' + entry.totalMoves + ' moves';
        r.appendChild(meta);
        r.addEventListener('click', function () {
          try {
            var replay = replayGameFromExport(entry.startCwn, entry.moves);
            loadGameFromReplay(replay);
          } catch (e) {
            window.alert('Could not replay this game: ' + e.message);
          }
        });
        homeRecentListEl.appendChild(r);
      });
    }
  }

  function openHome() {
    renderHome();
    return showScreen('home');
  }

  if (homeContinueBtn) homeContinueBtn.addEventListener('click', function () { showScreen('game'); });
  if (homePuzzleBtn) homePuzzleBtn.addEventListener('click', openPuzzle);
  if (homePlayBtn) homePlayBtn.addEventListener('click', backToSetup);
  if (homeBotsBtn) homeBotsBtn.addEventListener('click', openBots);
  if (homeRulesBtn) homeRulesBtn.addEventListener('click', openRules);

  // A ?cwn=<encoded position> URL (see shareCurrentPosition) loads straight
  // into that position instead of the normal setup screen - and always wins
  // over whatever route (if any) is also in the URL's hash: a shared board
  // link must land on the board, full stop. loadGameFromReplay() calls
  // showScreen('game'), which overwrites the hash to #/game itself, so a
  // combined link like index.html?cwn=...#/games still ends up showing the
  // board with the hash normalized to reflect that, not stuck on #/games.
  // Falls back to normal setup (and hash-based routing, below) on any
  // decode failure - a malformed/tampered link should never leave the page
  // stuck instead of just landing somewhere real.
  // A4: &mode=analysis opens the same ?cwn= position in Analysis mode
  // instead of as a live, continuable game. Only the exact value 'analysis'
  // does anything - any other mode (a typo, a future value this build
  // doesn't know, a tampered link) falls through to the live-game load,
  // because that is what a ?cwn= link has always meant and an unrecognized
  // extra param is not a reason to refuse to show someone a board.
  var searchParams = new URLSearchParams(location.search);
  var cwnParam = searchParams.get('cwn');
  var analysisRequested = searchParams.get('mode') === 'analysis';
  var loadedFromCwn = false;
  if (cwnParam) {
    try {
      var sharedState = GL.decodeCwn(cwnParam);
      // Both paths hide setup-screen/show game-screen themselves -
      // renderPlayerCountButtons()/renderPlayerList() below still run
      // regardless, so setup is ready and waiting for whenever "New Game" is
      // clicked later, same as any other game. Neither needs to ask about
      // losing a game in progress: `state` is still undefined this early in
      // a fresh page load, so there is nothing in progress to lose.
      if (analysisRequested) {
        loadPositionForAnalysis(cwnParam, sharedState);
      } else {
        loadGameFromReplay({ state: sharedState, boardHistory: [sharedState.board], moveList: [], startCwn: cwnParam });
      }
      loadedFromCwn = true;
    } catch (e) {
      console.error('Invalid ?cwn= link, falling back to normal setup.', e);
      if (homeNoticeEl) {
        homeNoticeEl.textContent = 'This shared position is invalid or incomplete. You can still start a new game below.';
        homeNoticeEl.classList.remove('hidden');
      }
    }
  }

  // Only reached when there's no (valid) ?cwn= - a bookmarked/shared
  // #/games or #/rules link should land there directly rather than always
  // starting on Home. 'home' is already the default view (see index.html),
  // so nothing to do there. 'game' has no standalone way to initialize from
  // a hash alone - it needs ?cwn=, an actually-started game, or puzzle
  // mode, none of which have happened yet at this exact point in a fresh
  // page load - so a bare #/game with nothing else in the URL is left on
  // the default Home screen rather than showing an empty, stateless board.
  // Never writes a hash back here either way - a plain visit's URL stays
  // clean until the player actually navigates.
  if (!loadedFromCwn) {
    var initialRoute = location.hash.replace(/^#\/?/, '');
    var initialScreen = SCREEN_FOR_ROUTE[initialRoute];
    if (initialScreen === 'history') { renderHistoryScreen(); applyScreen('history'); }
    else if (initialScreen === 'bots') { renderBotsScreen(); applyScreen('bots'); }
    else if (initialScreen === 'engine') applyScreen('engine');
    else if (initialScreen === 'settings') { renderSettingsScreen(); applyScreen('settings'); }
    else if (initialScreen) applyScreen(initialScreen); // rules/home/setup/game - no extra render step needed
  }

  // Every branch above except history/bots/engine/settings leaves that
  // screen's own render*() never having run - Home in particular is the
  // static default now, so without this call it would sit empty on a plain
  // page load until goHome() is clicked once. Also covers renderNav(),
  // which every branch above needs regardless (keeps #nav-list from
  // sitting empty until the next real transition or the js/puzzles.json
  // fetch happens to resolve).
  renderHome();
  renderNav();

  renderPlayerCountButtons();
  renderPlayerList();
})();

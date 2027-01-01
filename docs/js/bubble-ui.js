/**
 * Lightweight UI state mirror & desktop active-tab pill tracker (V11).
 *
 * Zero <canvas> elements, zero requestAnimationFrame loops, zero continuous timers,
 * zero pointermove listeners, zero ambient particles.
 */

const desktopFine =
  typeof window !== 'undefined' && typeof window.matchMedia === 'function'
    ? window.matchMedia('(min-width: 900px) and (pointer: fine)')
    : null;

function mirrorState() {
  const { dataset } = document.body;
  const panels = [...document.querySelectorAll('.tab-panel')];
  const rig = document.getElementById('bubbleRig');
  const set = (key, value) => {
    if (dataset[key] !== value) dataset[key] = value;
  };
  const read = () => {
    set('view', panels.find((p) => !p.hidden)?.id.replace('tab-', '') || 'scan');
    set('camera', rig?.dataset.camera || 'idle');
  };
  read();
  const watch = new MutationObserver(read);
  panels.forEach((p) => watch.observe(p, { attributes: true, attributeFilter: ['hidden'] }));
  if (rig) watch.observe(rig, { attributes: true, attributeFilter: ['data-camera'] });
}

function initDesktopDockIndicator() {
  const dock = document.querySelector('.dock-top');
  const bubble = dock?.querySelector('.dock-bubble');
  if (!dock || !bubble) return;

  const buttons = [...dock.querySelectorAll('button')];
  const place = () => {
    if (!desktopFine?.matches) {
      bubble.style.opacity = '0';
      return;
    }
    const active = dock.querySelector('button.is-active') || buttons[0];
    if (!active || active.offsetWidth === 0) {
      bubble.style.opacity = '0';
      return;
    }
    bubble.style.width = `${active.offsetWidth}px`;
    bubble.style.height = `${active.offsetHeight}px`;
    bubble.style.transform = `translate3d(${active.offsetLeft}px, ${active.offsetTop}px, 0)`;
    bubble.style.opacity = '1';
  };

  place();
  const watch = new MutationObserver(place);
  buttons.forEach((b) => watch.observe(b, { attributes: true, attributeFilter: ['class'] }));
  if (typeof ResizeObserver === 'function') {
    new ResizeObserver(place).observe(dock);
  }
  window.addEventListener('resize', place, { passive: true });
  desktopFine?.addEventListener?.('change', place);
  if (document.fonts?.ready) {
    document.fonts.ready.then(place).catch(() => {});
  }
}

mirrorState();
initDesktopDockIndicator();

export default function ({ data, setTriggerValue }) {
    const scroller = document.querySelector('[data-testid="stMain"]') || document.scrollingElement;
    const source = new EventSource(data);
    let frameId = 0;
    let lastTime = 0;
    let position = 0;
    let target = 0;

    const maxScroll = () => Math.max(0, scroller.scrollHeight - scroller.clientHeight);
    const clamp = (value, max) => Math.min(max, Math.max(0, value));

    function animate(time) {
        frameId = 0;
        const dt = Math.min(0.06, Math.max(0.001, (time - lastTime) / 1000));
        lastTime = time;
        const max = maxScroll();
        target = clamp(target, max);
        const delta = target - position;
        if (Math.abs(delta) > 0.4) {
            position = clamp(position + delta * (1 - Math.exp(-dt / 0.085)), max);
            frameId = requestAnimationFrame(animate);
        } else {
            position = target;
        }
        scroller.scrollTo({ top: Math.round(position), behavior: 'instant' });
    }

    source.onmessage = ({ data }) => {
        const [direction, fraction] = JSON.parse(data);
        if (direction !== -1 && direction !== 1) return;
        const share = Math.min(0.95, Math.max(0.05, Number.isFinite(fraction) && fraction > 0 ? fraction : 0.55));
        const step = Math.min(560, Math.max(160, scroller.clientHeight * share));
        if (!frameId) position = target = scroller.scrollTop;
        target = clamp(target + direction * step, maxScroll());
        if (!frameId) {
            lastTime = performance.now();
            frameId = requestAnimationFrame(animate);
        }
    };

    function stopAnimation() {
        cancelAnimationFrame(frameId);
        frameId = 0;
    }

    function close() {
        source.close();
        stopAnimation();
    }

    function resetSwitch() {
        close();
        setTriggerValue('disconnected', true);
    }

    function onPageShow(event) {
        if (event.persisted) resetSwitch();
    }

    source.onerror = resetSwitch;
    scroller.addEventListener('wheel', stopAnimation, { passive: true });
    scroller.addEventListener('touchstart', stopAnimation, { passive: true });
    window.addEventListener('pagehide', close);
    window.addEventListener('pageshow', onPageShow);

    return () => {
        close();
        scroller.removeEventListener('wheel', stopAnimation);
        scroller.removeEventListener('touchstart', stopAnimation);
        window.removeEventListener('pagehide', close);
        window.removeEventListener('pageshow', onPageShow);
    };
}

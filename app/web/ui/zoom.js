// A picture's zoom and place on a stage (ui/viewer.js). The picture is drawn at its own size and moved and scaled
// by one transform, so that zooming keeps the point under the pointer still. It is fitted at first, never larger
// than its own size; zoomed from half the fitted size up to 16 times; dragged while it is larger than the stage,
// and kept against the stage's edges, or in its middle where it is smaller. The wheel (or a pinch) zooms where the
// pointer is; a double click goes between fitted and its own size (twice that for a picture the stage holds whole).
const MAX = 16, STEP = 1.25, PIXELS = 3; // the largest zoom, a step of the buttons and keys, where pixels show square

/** The zoom of `img` on `stage`. `changed(scale, fitted)` is called after every change. `beside()` is called for a
 *  click on the stage beside the picture, one that did not drag it. */
export function zoomer(stage, img, changed, beside) {
    let [w, h, s, x, y, fitted] = [1, 1, 1, 0, 0, true];
    const size = () => [stage.clientWidth, stage.clientHeight];
    const fit = () => { const [sw, sh] = size(); return Math.min(sw / w, sh / h, 1); };

    function place(smooth) {
        const [sw, sh] = size(), [dw, dh] = [w * s, h * s];
        x = dw <= sw ? (sw - dw) / 2 : Math.min(0, Math.max(sw - dw, x));
        y = dh <= sh ? (sh - dh) / 2 : Math.min(0, Math.max(sh - dh, y));
        img.classList.toggle("moving", !smooth);
        img.classList.toggle("pixels", s >= PIXELS);
        img.style.transform = `translate(${x}px, ${y}px) scale(${s})`;
        stage.classList.toggle("pannable", dw > sw + 0.5 || dh > sh + 0.5);
        changed(s, fitted);
    }
    /** Zoom to `next`, the point (cx, cy) of the stage staying where it is: by default its middle. */
    function to(next, smooth = true, cx = size()[0] / 2, cy = size()[1] / 2) {
        next = Math.min(MAX, Math.max(fit() / 2, next));
        [x, y] = [cx - ((cx - x) * next) / s, cy - ((cy - y) * next) / s];
        [s, fitted] = [next, false];
        place(smooth);
    }
    const refit = (smooth = true) => { [s, fitted] = [fit(), true]; place(smooth); };
    const at = e => { const r = stage.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };

    stage.addEventListener("wheel", e => {
        e.preventDefault();
        const lines = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? stage.clientHeight : 1;
        to(s * Math.exp(-e.deltaY * lines * (e.ctrlKey ? 0.01 : 0.002)), false, ...at(e)); // a pinch comes as the wheel with Ctrl, in small steps
    }, { passive: false });
    img.addEventListener("dblclick", e => {
        const whole = Math.max(1, fit() * 2);
        if (fitted || s < whole - 1e-3) to(fitted ? whole : Math.max(whole, s), true, ...at(e));
        else refit();
    });

    // A drag moves the picture once the pointer has gone 4 px; till then a press is a click.
    let drag = null, dragged = false;
    stage.addEventListener("pointerdown", e => { if (e.button === 0) drag = { id: e.pointerId, from: [e.clientX, e.clientY], was: [x, y], moving: false }; });
    stage.addEventListener("pointermove", e => {
        if (!drag || e.pointerId !== drag.id) return;
        const [dx, dy] = [e.clientX - drag.from[0], e.clientY - drag.from[1]];
        if (!drag.moving) {
            if (Math.hypot(dx, dy) < 4 || !stage.classList.contains("pannable")) return;
            drag.moving = true;
            stage.setPointerCapture(e.pointerId);
            stage.classList.add("dragging");
        }
        [x, y, fitted] = [drag.was[0] + dx, drag.was[1] + dy, false];
        place(false);
    });
    const end = () => { if (drag?.moving) [dragged, drag] = [true, null]; else drag = null; stage.classList.remove("dragging"); };
    stage.addEventListener("pointerup", end);
    stage.addEventListener("pointercancel", end);
    stage.addEventListener("click", e => {
        if (dragged) return void (dragged = false); // the click that ends a drag
        if (e.target === stage) beside();
    });
    new ResizeObserver(() => (fitted ? refit(false) : place(false))).observe(stage);

    return {
        /** A new picture, of `width` by `height`, fitted. */
        load(width, height) { [w, h] = [Math.max(1, width), Math.max(1, height)]; refit(false); },
        in: () => to(s * STEP),
        out: () => to(s / STEP),
        fit: () => refit(),
        actual: () => to(1),
    };
}

// A module that meets the spec pqueue.txt: what `lab/qquality.py check` proves the spec's checks on.
export class PriorityQueue {
    #heap = []; // entries { item, priority, order }
    #place = new Map(); // item -> its index in the heap
    #pushed = 0;

    get size() {
        return this.#heap.length;
    }

    #before(a, b) {
        return a.priority < b.priority || (a.priority === b.priority && a.order < b.order);
    }

    #put(entry, i) {
        this.#heap[i] = entry;
        this.#place.set(entry.item, i);
    }

    #up(i) {
        const entry = this.#heap[i];
        while (i > 0) {
            const parent = (i - 1) >> 1;
            if (!this.#before(entry, this.#heap[parent])) break;
            this.#put(this.#heap[parent], i);
            i = parent;
        }
        this.#put(entry, i);
        return i;
    }

    #down(i) {
        const entry = this.#heap[i], n = this.#heap.length;
        for (;;) {
            let child = 2 * i + 1;
            if (child >= n) break;
            if (child + 1 < n && this.#before(this.#heap[child + 1], this.#heap[child])) child++;
            if (!this.#before(this.#heap[child], entry)) break;
            this.#put(this.#heap[child], i);
            i = child;
        }
        this.#put(entry, i);
    }

    push(item, priority) {
        if (this.#place.has(item)) throw new Error("the item is already in the queue");
        this.#heap.push({ item, priority, order: this.#pushed++ });
        this.#up(this.#heap.length - 1);
        return this;
    }

    peek() {
        return this.#heap[0]?.item;
    }

    pop() {
        const first = this.#heap[0];
        if (first) this.remove(first.item);
        return first?.item;
    }

    has(item) {
        return this.#place.has(item);
    }

    priority(item) {
        return this.#heap[this.#place.get(item)]?.priority;
    }

    update(item, priority) {
        const i = this.#place.get(item);
        if (i === undefined) return false;
        this.#heap[i].priority = priority;
        this.#down(this.#up(i));
        return true;
    }

    remove(item) {
        const i = this.#place.get(item);
        if (i === undefined) return false;
        this.#place.delete(item);
        const last = this.#heap.pop();
        if (i < this.#heap.length) {
            this.#put(last, i);
            this.#down(this.#up(i));
        }
        return true;
    }

    toArray() {
        return [...this.#heap].sort((a, b) => a.priority - b.priority || a.order - b.order).map(entry => entry.item);
    }
}

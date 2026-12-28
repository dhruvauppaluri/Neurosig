// Fixed-capacity buffer. Pushing into a full buffer overwrites the oldest item.
export class RingBuffer<T> {
  readonly capacity: number;
  private readonly slots: (T | undefined)[];
  private head = 0;
  private count = 0;

  constructor(capacity: number) {
    if (!Number.isInteger(capacity) || capacity < 1) {
      throw new RangeError(`ring capacity must be a positive integer, got ${capacity}`);
    }
    this.capacity = capacity;
    this.slots = new Array<T | undefined>(capacity);
  }

  get size(): number {
    return this.count;
  }

  push(item: T): void {
    this.slots[(this.head + this.count) % this.capacity] = item;
    if (this.count < this.capacity) {
      this.count += 1;
    } else {
      this.head = (this.head + 1) % this.capacity;
    }
  }

  /** Index 0 is the oldest retained item. */
  at(index: number): T {
    if (!Number.isInteger(index) || index < 0 || index >= this.count) {
      throw new RangeError(`ring index ${index} out of range 0..${this.count - 1}`);
    }
    return this.slots[(this.head + index) % this.capacity] as T;
  }

  latest(): T | undefined {
    return this.count === 0 ? undefined : this.at(this.count - 1);
  }

  forEach(visit: (item: T, index: number) => void): void {
    for (let i = 0; i < this.count; i += 1) visit(this.at(i), i);
  }

  toArray(): T[] {
    const out: T[] = [];
    this.forEach((item) => out.push(item));
    return out;
  }

  /** Keeps only the items for which `keep` is true, preserving order. */
  retain(keep: (item: T) => boolean): void {
    const kept = this.toArray().filter(keep);
    this.clear();
    for (const item of kept) this.push(item);
  }

  clear(): void {
    this.slots.fill(undefined);
    this.head = 0;
    this.count = 0;
  }
}

// Tiny in-memory token buckets (per process). Keys are anonymous writer ids; no IPs are used.
export class RateLimiter {
  private buckets = new Map<string, { tokens: number; ts: number }>();
  private capacity: number;
  private refillPerSec: number;
  private now: () => number;

  constructor(capacity: number, refillPerSec: number, now: () => number = Date.now) {
    this.capacity = capacity;
    this.refillPerSec = refillPerSec;
    this.now = now;
  }

  /** Try to take `n` tokens; returns false if the bucket does not have enough. */
  take(key: string, n = 1): boolean {
    const t = this.now();
    let b = this.buckets.get(key);
    if (!b) {
      b = { tokens: this.capacity, ts: t };
      this.buckets.set(key, b);
    }
    b.tokens = Math.min(this.capacity, b.tokens + ((t - b.ts) / 1000) * this.refillPerSec);
    b.ts = t;
    if (b.tokens < n) return false;
    b.tokens -= n;
    if (this.buckets.size > 50_000) this.sweep();
    return true;
  }

  private sweep() {
    const t = this.now();
    for (const [k, b] of this.buckets) {
      if (b.tokens + ((t - b.ts) / 1000) * this.refillPerSec >= this.capacity) this.buckets.delete(k);
    }
  }
}

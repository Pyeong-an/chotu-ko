// Framework-neutral interface. The app supplies the native adapter.
export type SpeechRequest = { text: string; context?: string; speed?: number };
export interface NativeSpeech {
  load(): Promise<void>;
  // Resolve after the final PCM frame plays. Reject or resolve on cancellation.
  play(id: string, request: SpeechRequest): Promise<void>;
  // Idempotent. Stop synthesis and flush queued audio before resolving.
  stop(id: string): Promise<void>;
  dispose(): Promise<void>;
}

export function createSpeech(native: NativeSpeech) {
  let generation = 0, current: string | undefined, closed = false;
  let chain: Promise<void> = Promise.resolve();
  let loaded = false;
  function cancel() {
    generation++;
    const id = current;
    current = undefined;
    if (id !== undefined) chain = chain.then(() => native.stop(id));
    return chain;
  }
  return {
    async speak({text, speed=1, context=''}: SpeechRequest) {
      if (closed) throw Error('Disposed');
      if (!text.trim() || text.length>400 || context.length>160 ||
          !Number.isFinite(speed) || speed<0.65 || speed>1.5) throw RangeError('Invalid speech input');
      cancel();
      const ticket = generation;
      chain = chain.then(async () => {
        if (ticket !== generation || loaded) return;
        await native.load();
        loaded = true;
      });
      await chain;
      if (ticket !== generation) return;
      const id = String(ticket);
      current = id;
      try { await native.play(id,{text,context,speed}); }
      finally { if (current === id) current = undefined; }
    },
    stop: cancel,
    async dispose() {
      if (closed) return;
      closed = true;
      try { await cancel(); } finally { await native.dispose(); }
    }
  };
}


import { createContext, useContext, useEffect, useState, useSyncExternalStore, type RefObject } from "react";
import type { FactoryController } from "./controller.ts";
import type { FactoryState } from "./store.ts";

export const ControllerContext = createContext<FactoryController | null>(null);

export function useController(): FactoryController {
  const controller = useContext(ControllerContext);
  if (!controller) throw new Error("FactoryController missing: render inside ControllerContext.Provider");
  return controller;
}

/**
 * Subscribes to part of the store. The selector must return a primitive or an object that is already stored in
 * the state (never a new object per call), or React will loop.
 */
export function useFactory<T>(selector: (state: FactoryState) => T): T {
  const controller = useController();
  const store = controller.store;
  return useSyncExternalStore(
    (listener) => store.subscribe(listener),
    () => selector(store.getState()),
    () => selector(store.getState()),
  );
}

export interface Size {
  width: number;
  height: number;
}

/** Tracks the CSS size of an element. Updates only when the size changes. */
export function useElementSize(ref: RefObject<HTMLElement>): Size {
  const [size, setSize] = useState<Size>({ width: 0, height: 0 });
  useEffect(() => {
    const element = ref.current;
    if (!element) return undefined;
    const update = (): void => {
      const width = element.clientWidth;
      const height = element.clientHeight;
      setSize((previous) => (previous.width === width && previous.height === height ? previous : { width, height }));
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    return () => observer.disconnect();
  }, [ref]);
  return size;
}

/** requestAnimationFrame loop that calls `frame` every animation frame until unmount. */
export function useAnimationFrame(frame: (wallMs: number) => void): void {
  useEffect(() => {
    let raf = 0;
    const loop = (now: number): void => {
      frame(now);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
    // `frame` is intentionally read once per mount; callers keep it stable with refs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
}

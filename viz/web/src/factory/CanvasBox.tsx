import { useEffect, useRef, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { prepareCanvas } from "./canvasSetup.ts";
import { useAnimationFrame, useElementSize } from "./hooks.ts";

export interface PaintTarget {
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
}

interface Props {
  height: number;
  /** Paints the canvas. Called on resize and whenever `paintKey` changes. */
  paint: (target: PaintTarget) => void;
  paintKey: string;
  label: string;
  className?: string;
  onPointerDown?: (event: ReactPointerEvent<HTMLCanvasElement>, width: number) => void;
  children?: ReactNode;
}

/** Canvas sized to its container with devicePixelRatio handling. Paints only when something it shows changed. */
export function CanvasBox({ height, paint, paintKey, label, className, onPointerDown, children }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const size = useElementSize(wrapRef);
  const paintRef = useRef(paint);
  paintRef.current = paint;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || size.width <= 0) return;
    const ctx = prepareCanvas(canvas, size.width, height);
    if (!ctx) return;
    paintRef.current({ ctx, width: size.width, height });
  }, [size.width, height, paintKey]);

  return (
    <div ref={wrapRef} className={`fx-canvas-box ${className ?? ""}`} style={{ height }}>
      <canvas
        ref={canvasRef}
        role="img"
        aria-label={label}
        onPointerDown={onPointerDown ? (event) => onPointerDown(event, size.width) : undefined}
      />
      {children}
    </div>
  );
}

/** Canvas repainted every animation frame, but only when `keyOf()` changes. Used for the playhead-driven lanes. */
export function LiveCanvas({
  height,
  keyOf,
  paint,
  label,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  labelText,
}: {
  height: number;
  keyOf: () => string;
  paint: (target: PaintTarget) => void;
  label: string;
  labelText?: string;
  onPointerDown?: (event: ReactPointerEvent<HTMLCanvasElement>, width: number) => void;
  onPointerMove?: (event: ReactPointerEvent<HTMLCanvasElement>, width: number) => void;
  onPointerUp?: (event: ReactPointerEvent<HTMLCanvasElement>, width: number) => void;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const size = useElementSize(wrapRef);
  const lastKey = useRef<string>("");
  const sizeRef = useRef(size);
  sizeRef.current = size;
  const heightRef = useRef(height);
  heightRef.current = height;
  const paintRef = useRef(paint);
  paintRef.current = paint;
  const keyRef = useRef(keyOf);
  keyRef.current = keyOf;

  useAnimationFrame(() => {
    const canvas = canvasRef.current;
    const current = sizeRef.current;
    if (!canvas || current.width <= 0) return;
    const drawHeight = heightRef.current;
    const key = `${current.width}x${drawHeight}|${keyRef.current()}`;
    if (key === lastKey.current) return;
    const ctx = prepareCanvas(canvas, current.width, drawHeight);
    if (!ctx) return;
    lastKey.current = key;
    paintRef.current({ ctx, width: current.width, height: drawHeight });
  });

  return (
    <div ref={wrapRef} className="fx-canvas-box" style={{ height }}>
      {labelText ? <span className="fx-lane-label">{labelText}</span> : null}
      <canvas
        ref={canvasRef}
        role="img"
        aria-label={label}
        onPointerDown={onPointerDown ? (event) => onPointerDown(event, sizeRef.current.width) : undefined}
        onPointerMove={onPointerMove ? (event) => onPointerMove(event, sizeRef.current.width) : undefined}
        onPointerUp={onPointerUp ? (event) => onPointerUp(event, sizeRef.current.width) : undefined}
      />
    </div>
  );
}
